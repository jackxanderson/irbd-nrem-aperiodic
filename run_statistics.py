"""
Statistical analysis for "Abnormalities in aperiodic and spindle activity during
non-REM sleep in isolated REM sleep behaviour disorder".

Usage:   python run_statistics.py
Input:   data/iRBD_dataset_deidentified.xlsx (from Zenodo)
Output:  results/tables.xlsx, one sheet per table in the paper
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/iRBD_dataset_deidentified.xlsx")
RESULTS = Path("results")
SEED = 42
N_PERM = 10_000

BASE = ["Age", "Sex"]
SYSTEM = ["Age", "Sex", "EEG system"]
GROUPS = ("Group", "HC", "iRBD")
OLFACTORY = ("Olfaction", "Hyposmia/Normosmia", "Anosmia")

APERIODIC = {f"{ch}_aperiodic_{par}": f"{ch} {par}"
             for ch in ("F3", "C3", "O1") for par in ("slope", "intercept")}
SPINDLES = [(ch, sp) for ch in ("C3", "F3") for sp in ("fast", "slow")]
DENSITY = {f"{ch}_{sp}_density": f"{ch} {sp}" for ch, sp in SPINDLES}
COUPLING_Z = {f"{ch}_{sp}_coupl_mag_z": f"{ch} {sp}" for ch, sp in SPINDLES}
COUPLING_RAW = {f"{ch}_{sp}_coupl_mag_raw": f"{ch} {sp}" for ch, sp in SPINDLES}
COUPLING_PPC = {f"{ch}_{sp}_ppc": f"{ch} {sp}" for ch, sp in SPINDLES}
COUPLED_DENSITY = {f"{ch}_{sp}_{kind}_density": f"{ch} {sp} {kind}"
                   for ch in ("C3", "F3") for sp in ("slow", "fast")
                   for kind in ("coupled", "uncoupled")}
PCT_COUPLED = {f"{ch}_{sp}_pct_coupled": f"{ch} {sp}" for ch, sp in SPINDLES}
BAND_POWER = {f"NREM_{ch}_{band}_power_dB": f"{ch} {band.lower()}"
              for ch in ("F3", "C3", "O1")
              for band in ("DELTA", "THETA", "ALPHA", "SIGMA", "BETA")}
SLEEP = {"TST_min": "Total sleep time (min)", "WASO_min": "Wake after sleep onset (min)",
         "SleepLatency_min": "Sleep latency (min)", "REMLatency_min": "REM latency (min)",
         "SleepEff_pct": "Sleep efficiency (%)", "AHI": "AHI (events/h)",
         "MinSpO2": "Minimum SpO2 (%)", "ArousalIndex": "Total arousal index (events/h)",
         "N1_pct": "N1 (% TST)", "N2_pct": "N2 (% TST)", "N3_pct": "N3 (% TST)",
         "REM_pct": "REM (% TST)"}
NEUROPSYCH = {"VF_letters_z": "Verbal fluency, letters (z)",
              "VF_animals_z": "Verbal fluency, animals (z)",
              "DigitSpan_ASS": "Digit span (ASS)", "TrailsA_z": "Trail Making A (z)",
              "TrailsB_z": "Trail Making B (z)", "Stroop3_ASS": "Stroop 3 (ASS)",
              "Stroop4_ASS": "Stroop 4 (ASS)", "Clock_total": "Clock drawing (/10)"}
CLINICAL = {"Age": "Age (years)", "Education_years": "Years of education",
            "ESS": "Epworth Sleepiness Scale", "SCOPA_nocturnal": "SCOPA-Sleep nocturnal",
            "SCOPA_daytime": "SCOPA-Sleep daytime", "MMSE": "MMSE",
            "MDS_UPDRS_III": "MDS-UPDRS III", "Sniffin_total": "Sniffin' Sticks total"}

# The 14 NREM measures used in the clinical, Cox and classification analyses
SLOW_FAST = [(ch, sp) for ch in ("F3", "C3") for sp in ("slow", "fast")]
NREM_14 = {**{c: f"{c[:2]} aperiodic {c.split('_')[-1]}" for c in APERIODIC},
           **{f"{ch}_{sp}_density": f"{ch} {sp} spindle density" for ch, sp in SLOW_FAST},
           **{f"{ch}_{sp}_coupl_mag_z": f"{ch} {sp} spindle coupling" for ch, sp in SLOW_FAST}}


# ----------------------------------------------------------------------- data
def load_data(path=DATA):
    df = pd.read_excel(path)
    df["Olfaction"] = np.where(df["Sniffin_total"] <= 6, "Anosmia", "Hyposmia/Normosmia")
    df.loc[df["Sniffin_total"].isna(), "Olfaction"] = np.nan
    for ch, sp in SPINDLES:
        n, r = df[f"{ch}_{sp}_n_coupled"], df[f"{ch}_{sp}_coupl_mag_raw"]
        df[f"{ch}_{sp}_ppc"] = ((n * r**2 - 1) / (n - 1)).where(n >= 2)
        df[f"{ch}_{sp}_pct_coupled"] = (100 * df[f"{ch}_{sp}_coupled_density"]
                                        / df[f"{ch}_{sp}_density"])
    return df


def min_coupled(df, n_min):
    """Blank the coupling-strength measures of participants with < n_min coupled spindles."""
    df = df.copy()
    for ch, sp in SPINDLES:
        cols = [f"{ch}_{sp}_coupl_mag_raw", f"{ch}_{sp}_coupl_mag_z", f"{ch}_{sp}_ppc"]
        df.loc[df[f"{ch}_{sp}_n_coupled"] < n_min, cols] = np.nan
    return df


# ----------------------------------------------------------------- statistics
def fdr(p):
    return stats.false_discovery_control(p, method="bh")


def residuals(y, X):
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def t_values(x, y, dof):
    """t for x in y ~ x, after covariates are regressed out (one test per column)."""
    sxx, syy, sxy = (x**2).sum(0), (y**2).sum(0), (x * y).sum(0)
    return sxy / np.sqrt((sxx * syy - sxy**2) / dof)


def permutations(v):
    rng = np.random.default_rng(SEED)
    return np.column_stack([rng.permutation(v) for _ in range(N_PERM)])


def permutation_ancova(df, column, covariates, groups=GROUPS):
    """Covariate-adjusted group difference, permuting group labels. Returns F and p."""
    label, _, target = groups
    d = df[[column, label] + covariates].dropna()
    C = np.column_stack([np.ones(len(d)), d[covariates]])
    g = (d[label] == target).to_numpy(float)
    dof = len(d) - C.shape[1] - 1
    y = residuals(d[column].to_numpy(float), C)[:, None]
    t = t_values(residuals(g, C)[:, None], y, dof)[0]
    t_null = t_values(residuals(permutations(g), C), y, dof)
    return t**2, (np.sum(np.abs(t_null) >= abs(t) - 1e-9) + 1) / (N_PERM + 1)


def permutation_regression(df, outcome, predictor, covariates=BASE):
    """Standardised beta, 95% CI and Freedman-Lane permutation p."""
    d = df[[outcome, predictor] + covariates].dropna()
    C = np.column_stack([np.ones(len(d)), d[covariates]])
    x, y = (residuals(stats.zscore(d[c].to_numpy(float), ddof=1), C)[:, None]
            for c in (predictor, outcome))
    dof = len(d) - C.shape[1] - 1
    t = t_values(x, y, dof)[0]
    beta = (x * y).sum() / (x**2).sum()
    half_width = stats.t.ppf(0.975, dof) * abs(beta / t)
    t_null = t_values(x, residuals(permutations(y[:, 0]), C), dof)
    p = (np.sum(np.abs(t_null) >= abs(t) - 1e-9) + 1) / (N_PERM + 1)
    return len(d), beta, beta - half_width, beta + half_width, p


def rayleigh(degrees):
    """Circular mean, circular SD and Rayleigh p."""
    a = np.deg2rad(degrees.dropna())
    n, C, S = len(a), np.cos(a).mean(), np.sin(a).mean()
    R = np.hypot(C, S)
    Z = n * R**2
    p = np.exp(-Z) * (1 + (2 * Z - Z**2) / (4 * n))
    return np.rad2deg(np.arctan2(S, C)) % 360, np.rad2deg(np.sqrt(-2 * np.log(R))), max(p, 0)


def watson_wheeler(a, b):
    a, b = a.dropna(), b.dropna()
    ranks = stats.rankdata(np.concatenate([a, b])) * 2 * np.pi / (len(a) + len(b))
    W = 2 * sum((np.cos(r).sum()**2 + np.sin(r).sum()**2) / len(r)
                for r in (ranks[:len(a)], ranks[len(a):]))
    return stats.chi2.sf(W, 2)


# ----------------------------------------------------------------- formatting
def fmt_p(p):
    return "<0.001" if p < 0.0005 else f"{p:.3f}"


def mean_sd(s, dp=2):
    return f"{s.mean():.{dp}f} ± {s.std():.{dp}f}"


def median_iqr(s):
    return f"{s.median():.3f} [{s.quantile(.25):.2f}, {s.quantile(.75):.2f}]"


# --------------------------------------------------------------------- tables
def compare(df, measures, covariates=BASE, groups=GROUPS, summary=mean_sd, system=False):
    """Group comparison of several measures, FDR-corrected across them.
    system=True adds the result with acquisition system as an extra covariate."""
    label, a, b = groups
    out = pd.DataFrame({"Measure": list(measures.values()),
                        a: [summary(df.loc[df[label] == a, c]) for c in measures],
                        b: [summary(df.loc[df[label] == b, c]) for c in measures]})
    F, p = zip(*(permutation_ancova(df, c, covariates, groups) for c in measures))
    out["F"], out["p"], out["pFDR"] = np.round(F, 3), p, fdr(p)
    if system:
        p = [permutation_ancova(df, c, SYSTEM, groups)[1] for c in measures]
        out["pFDR (+ acquisition system)"] = fdr(p)
    return out


def compare_clinical(df, measures, groups):
    """Unadjusted comparison: Welch t-test (age, education) or Mann-Whitney U."""
    label, a, b = groups
    rows = []
    for column, name in measures.items():
        x, y = (df.loc[df[label] == g, column].dropna() for g in (a, b))
        if len(x) == 0:
            rows.append([name, "", mean_sd(y), np.nan])
            continue
        test = (stats.ttest_ind(x, y, equal_var=False) if column in ("Age", "Education_years")
                else stats.mannwhitneyu(x, y))
        rows.append([name, mean_sd(x), mean_sd(y), test.pvalue])
    male = pd.crosstab(df[label], df["Sex"]).loc[[a, b]]
    n_pct = [f"{r[1]} ({100 * r[1] / r.sum():.1f}%)" for _, r in male.iterrows()]
    rows.insert(1, ["Male sex, n (%)", *n_pct, stats.fisher_exact(male)[1]])
    return pd.DataFrame(rows, columns=["Variable", a, b, "p"])


def coupling_phase(df, groups=GROUPS):
    label, a, b = groups
    rows = []
    for ch, sp in SPINDLES:
        x, y = (df.loc[df[label] == g, f"{ch}_{sp}_coupl_angle_deg"] for g in (a, b))
        (ma, sa, pa), (mb, sb, pb) = rayleigh(x), rayleigh(y)
        rows.append([f"{ch} {sp}", round(ma, 1), round(sa, 1), pa,
                     round(mb, 1), round(sb, 1), pb, watson_wheeler(x, y)])
    out = pd.DataFrame(rows, columns=["Measure", f"{a} mean angle", f"{a} SD", f"{a} Rayleigh p",
                                      f"{b} mean angle", f"{b} SD", f"{b} Rayleigh p",
                                      "Watson-Wheeler p"])
    out["Watson-Wheeler pFDR"] = fdr(out["Watson-Wheeler p"])
    return out


def sleep_stage_association(df):
    """Aperiodic slope ~ age + sex + group + % of sleep time in each stage."""
    d = df.assign(iRBD=(df["Group"] == "iRBD").astype(float))
    rows = []
    for ch in ("F3", "C3", "O1"):
        for stage in ("N1", "N2", "N3"):
            x, y = f"{stage}_pct", f"{ch}_aperiodic_slope"
            s = d[[x, y, "Age", "Sex", "iRBD"]].dropna()
            C = np.column_stack([np.ones(len(s)), s[["Age", "Sex", "iRBD"]]])
            rx, ry = (residuals(s[c].to_numpy(float), C)[:, None] for c in (x, y))
            dof = len(s) - C.shape[1] - 1
            t = t_values(rx, ry, dof)[0]
            beta = (rx * ry).sum() / (rx**2).sum()
            rows.append([ch, stage, round(beta, 4), round(beta / t, 4), round(t, 2),
                         2 * stats.t.sf(abs(t), dof), round(t**2 / (t**2 + dof), 3)])
    out = pd.DataFrame(rows, columns=["Channel", "Stage", "beta", "SE", "t", "pFDR", "Partial R2"])
    out["pFDR"] = fdr(out["pFDR"])
    return out


def clinical_associations(irbd):
    tables = []
    for score, name in (("MMSE", "MMSE"), ("MDS_UPDRS_III", "MDS-UPDRS III")):
        rows = [permutation_regression(irbd, score, c) for c in NREM_14]
        n, beta, low, high, p = zip(*rows)
        tables.append(pd.DataFrame({
            "Measure": list(NREM_14.values()), "Score": name, "n": n, "beta": np.round(beta, 2),
            "95% CI": [f"{l:.2f} to {h:.2f}" for l, h in zip(low, high)], "p": p, "pFDR": fdr(p)}))
    return pd.concat(tables)


def cox_models(irbd):
    """One age- and sex-adjusted model per measure; hazard ratio per 1-SD decrease."""
    rows = []
    for column, name in NREM_14.items():
        column = column.replace("coupl_mag_z", "ppc")   # coupling enters as PPC
        d = irbd[[column, "Age", "Sex", "followup_years", "Converter"]].dropna()
        d[column] = -(d[column] - d[column].mean()) / d[column].std()
        fit = CoxPHFitter().fit(d, "followup_years", "Converter").summary.loc[column]
        rows.append([name, len(d), *fit[["exp(coef)", "exp(coef) lower 95%",
                                         "exp(coef) upper 95%"]].round(2), fit["p"]])
    return pd.DataFrame(rows, columns=["Measure", "n", "HR", "CI low", "CI high", "p"])


def median_split(irbd, column):
    """Participants with follow-up, labelled by a median split of one measure."""
    d = irbd.dropna(subset=[column, "followup_years"])
    return d.assign(High=d[column] >= d[column].median())


def log_rank(irbd, column):
    d = median_split(irbd, column)
    hi, lo = d[d["High"]], d[~d["High"]]
    return logrank_test(hi["followup_years"], lo["followup_years"],
                        hi["Converter"], lo["Converter"]).p_value


def classification(df):
    """Random forest and LASSO, stratified five-fold cross-validation."""
    d = df[["Group", *NREM_14]].dropna()
    X, y = d[list(NREM_14)].to_numpy(), (d["Group"] == "iRBD").astype(int).to_numpy()
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    forest = RandomForestClassifier(1000, class_weight="balanced", oob_score=True,
                                    random_state=SEED, n_jobs=-1)
    lasso = make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=20, cv=5, penalty="l1", solver="liblinear", scoring="roc_auc", random_state=SEED))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob = {name: cross_val_predict(m, X, y, cv=folds, method="predict_proba")[:, 1]
                for name, m in (("forest", forest), ("lasso", lasso))}
        forest.fit(X, y)
        lasso.fit(X, y)
    names = list(NREM_14.values())
    coef = pd.Series(lasso[-1].coef_[0], names)
    return {"y": y, "forest_prob": prob["forest"], "oob": forest.oob_score_,
            "forest_auc": roc_auc_score(y, prob["forest"]),
            "lasso_auc": roc_auc_score(y, prob["lasso"]),
            "importance": pd.Series(forest.feature_importances_, names).sort_values(ascending=False),
            "lasso_coef": coef[coef != 0].sort_values(key=abs, ascending=False)}


def in_text_results(df, irbd, ml):
    years, conv = irbd["followup_years"], irbd["Converter"] == 1
    quart = lambda s: f"{s.median():.1f} (IQR {s.quantile(.25):.1f}-{s.quantile(.75):.1f})"
    rows = [("Follow-up, years: median (IQR)", quart(years)),
            ("Follow-up, years: mean (range)", f"{years.mean():.1f} ({years.min()}-{years.max()})"),
            *[(f"Followed for at least {n} year(s)", int((years >= n).sum())) for n in (1, 2, 5)],
            ("Converters", ", ".join(f"{n} {t}" for t, n in irbd["Converter_type"].value_counts().items())),
            ("Time to conversion, years: median (IQR)", quart(years[conv])),
            ("Follow-up of non-converters, years: median (IQR)", quart(years[~conv])),
            ("Median split of F3 slope, log-rank p", fmt_p(log_rank(irbd, "F3_aperiodic_slope"))),
            ("Median split of C3 intercept, log-rank p", fmt_p(log_rank(irbd, "C3_aperiodic_intercept"))),
            ("Random forest cross-validated AUC", f"{ml['forest_auc']:.3f}"),
            ("Random forest out-of-bag accuracy", f"{ml['oob']:.3f}"),
            ("LASSO cross-validated AUC", f"{ml['lasso_auc']:.3f}")]
    return pd.DataFrame(rows, columns=["Result", "Value"])


def all_tables(df):
    irbd = df[df["Group"] == "iRBD"]
    outcome = irbd.assign(Outcome=np.where(irbd["Converter"] == 1, "Converter", "Non-converter"))
    irbd_only = ["SCOPA_nocturnal", "SCOPA_daytime", "MDS_UPDRS_III", "Sniffin_total"]
    baseline = df.copy()
    baseline.loc[baseline["Group"] == "HC", irbd_only] = np.nan
    all2, all20, irbd2 = min_coupled(df, 2), min_coupled(df, 20), min_coupled(irbd, 2)
    sd3 = lambda s: mean_sd(s, 3)
    ml = classification(df)

    counts = pd.DataFrame({f"{g} total spindles": [
        mean_sd(df.loc[df["Group"] == g, f"{ch}_{sp}_n_spindles"], 0) for ch, sp in SPINDLES]
        for g in ("HC", "iRBD")})
    strength = pd.concat([
        compare(d, m, summary=sd3).assign(Statistic=name, Sample=f"At least {n} coupled spindles")
        for n, d in ((2, all2), (20, all20))
        for name, m in (("Raw MRL", COUPLING_RAW), ("PPC", COUPLING_PPC), ("MRL z-score", COUPLING_Z))])

    return {
        "Table 1": compare_clinical(baseline, CLINICAL, GROUPS),
        "Table 2 + S3": compare(df, APERIODIC, summary=median_iqr, system=True),
        "S1": compare(df, NEUROPSYCH, covariates=["Sex"]),
        "S2": compare(df, SLEEP),
        "S4": sleep_stage_association(df),
        "S5 + S6": compare(df, BAND_POWER, system=True),
        "S7 + S8": compare(df, DENSITY, summary=sd3, system=True),
        "S9": compare(df, COUPLED_DENSITY, system=True),
        "S10": pd.concat([compare(df, PCT_COUPLED, system=True), counts], axis=1),
        "S11": strength,
        "S12": compare(all2, COUPLING_Z, system=True),
        "S13": coupling_phase(df),
        "S14": ml["importance"].round(3).rename_axis("Measure").reset_index(name="Importance"),
        "S15": ml["lasso_coef"].round(3).rename_axis("Measure").reset_index(name="Coefficient"),
        "S16": clinical_associations(irbd),
        "S17": compare_clinical(irbd, dict(list(CLINICAL.items())[:-1]), OLFACTORY),
        "S18": compare(irbd, APERIODIC, groups=OLFACTORY, summary=median_iqr),
        "S19": compare(irbd, DENSITY, groups=OLFACTORY, summary=sd3),
        "S20": coupling_phase(irbd, OLFACTORY),
        "S21": compare(irbd2, COUPLING_PPC, groups=OLFACTORY, summary=sd3),
        "S22": compare(irbd, NEUROPSYCH, covariates=["Sex"], groups=OLFACTORY),
        "S23": compare_clinical(outcome, CLINICAL, ("Outcome", "Non-converter", "Converter")),
        "S24": cox_models(irbd),
        "In-text results": in_text_results(df, irbd, ml),
    }


def save_tables(tables, path):
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in tables.items():
            table = table.copy()
            for c in table.columns:
                if c == "p" or c.startswith("pFDR") or " p" in c:
                    table[c] = [fmt_p(v) if pd.notna(v) else "" for v in table[c]]
            table.to_excel(writer, sheet_name=name, index=False)
            for column in writer.sheets[name].columns:
                width = max(len(str(cell.value or "")) for cell in column)
                writer.sheets[name].column_dimensions[column[0].column_letter].width = width + 2


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    save_tables(all_tables(load_data()), RESULTS / "tables.xlsx")
    print(f"Saved {RESULTS / 'tables.xlsx'}")
