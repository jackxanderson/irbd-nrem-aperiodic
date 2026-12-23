# NREM aperiodic and spindle activity in iRBD

Analysis code for *Abnormalities in aperiodic and spindle activity during non-REM sleep in isolated REM sleep behaviour disorder* (Anderson et al.).

1. Download `iRBD_dataset_deidentified.xlsx` from [Zenodo](https://doi.org/10.5281/zenodo.25558231) into a folder called `data/`.
2. Run (Python 3.13):

```bash
pip install -r requirements.txt
python run_statistics.py   # all tables   -> results/tables.xlsx
python make_figures.py     # Figures 1, 2 and S1 -> results/
```

Ages in the public dataset are rounded to whole years, so some values differ from the paper in the third decimal place.
