# Improvement of "Productivity and Selection of Human Capital with Machine Learning" (Chalfin, Danieli, Hillis, Jelveh, Luca, Ludwig and Mullainathan)

American Economic Review: Papers and Proceedings 106(5): 124-127 (2016), https://doi.org/10.1257/aer.p20161029

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the
article and its appendix by the census project, that goes from police officer records to a machine-learning risk ranking and to the
replacement exercise behind Figure 1 (removing the tenth of officers rated riskiest and refilling from the middle of the ranking), with tests
on made-up files. Everything is in `improved/`. It holds none of the authors' materials and no data: `improved/out/made-up` is made up.

## Where to get the original materials

- **The article and its supplemental appendix**: https://doi.org/10.1257/aer.p20161029 (the appendix PDF, P2016_1029_app.pdf, is linked
  from that page). The authors' replication package holds a note on how to ask for the restricted data and a license, no code.
- **The officer records**: ICPSR study 3977, restricted use, through an agreement with the National Archive of Criminal Justice Data.

## Running

Python 3 with numpy, pandas and scikit-learn, and PyMuPDF, which reads the predictor means and spreads of the appendix for the made-up file. Put the appendix PDF in a folder (the code reads the predictor list from it), then from `improved/`:

    python3 code/run_all.py <folder with the appendix PDF> --made-up     # made-up officers, the chain and the 15 checks

On the real records: map their columns as `code/settings.py` describes, then run without `--made-up`; `test/compare_targets.py` then compares with the printed numbers.
