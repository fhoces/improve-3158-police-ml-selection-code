# Improvement report: Productivity and Selection of Human Capital with Machine Learning

| | |
|---|---|
| Study | Productivity and Selection of Human Capital with Machine Learning |
| Authors | Aaron Chalfin, Oren Danieli, Andrew Hillis, Zubin Jelveh, Michael Luca, Jens Ludwig and Sendhil Mullainathan, 2016 |
| Version used | American Economic Review: Papers and Proceedings 106(5): 124-127, https://doi.org/10.1257/aer.p20161029, with the publisher's supplemental appendix of January 11, 2016 |
| Census score before | 2 of 6: method described in detail; no code or data published: the replication package holds only a note on how to ask for the restricted data, and a license |
| Census score after | 3 of 6: code for the whole chain to the main result, written from the paper and its appendix; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus 5.5, under the census project's improvement protocol |
| Cost | 4.66 dollars at API list prices: 2.36 for the searches, the code and its checks and 2.30 for the second check and this repository |

## 1. Summary
The authors published no code, and the police records they use are released only under a restricted use agreement.
This repository adds Python code, written from the article and its appendix, for the chain from one row per officer to
the main result: the change in police shootings when the tenth of officers that machine learning rates as riskiest is
replaced with officers from the middle of its ranking (printed: -4.81 percent, Figure 1). It has run only on made-up
files, so it reproduces no published number; with the officer records it would test the main result directly.

## 2. What the authors published
The article (four pages) and a supplemental appendix that describes the data, the model and the replacement exercise,
with summary tables and a table of results for three middle ranges (appendix Table 5). The replication package at
openICPSR (project 113448, version 1) holds a note on how to request the police and teacher data, and a license; no
code and no data. Searched on 29 December 2026: GitHub repositories by title and by topic (none); DataCite by title,
authors and DOI (only the known package and the two source data sets, ICPSR 3977 for the police and 34414 for the
teachers). The census had searched the authors' pages, Zenodo, OSF, Hugging Face and the web on 22 and 23 December 2026
and found nothing more.

## 3. What was improved
`code/chain.py` holds the chain in six steps: read the officer file through a column map; split the officers at random
into a training and a test set; fit stochastic gradient boosting (Bernoulli deviance) on the training set, with the
number of trees, the learning rate and the number of terminal nodes chosen by five-fold cross-validation; predict the
risk of each test officer; in each academy class, remove the riskiest tenth and replace them with officers drawn with
replacement from the middle of the same ranking, 1,000 times, and report the median percent change in the number of
officers with the outcome and a 95 percent interval; and the same exercise with the department's own ranking of
applicants. Race is in the file and is left out of the model, as the paper says.

`code/settings.py` holds every choice the paper leaves open as a named switch, with its place in the paper.
`code/make_fake.py` writes a made-up officer file (1,949 officers in 17 classes of uneven size, the 81 predictors and
the eight outcomes of appendix Tables 1 and 2, with blanks in a few predictors). It reads the names and the means of
the variables from the appendix at run time. `code/run_all.py` runs everything with one command.
`test/test_chain.py` holds the checks and the planted errors; `test/targets.tsv` and `test/compare_targets.py` compare
a run on the real data with the printed numbers.

## 4. How it was checked
All checks ran on made-up files (`out/checks.txt`), 15 of 15 as expected:
- A hand-built example of two classes where the answer is known exactly: every one of the replacement draws gives
  -1/19, that is -5.263158 percent; the code gives the same to six decimals.
- The mean of 20,000 replacement draws on a random file against the exact expected change: -31.743 against -31.766.
- The same seed gives the same draws; the department's last-ranked applicant is the one removed; race is in the file
  and not among the predictors; the made-up file has 1,949 officers in 17 classes.
- On the made-up file, which has a built-in link between some predictors and the outcomes, the machine learning
  ranking lowers the count of officers with a shooting (median -25.0 percent on made-up data) and does better than the
  weakly informative made-up department rank (-5.8 percent). These numbers say nothing about the study.
- Six planted errors, each a one-line change in a copy of the code, are all caught: race used as a predictor; the
  ranking pooled over classes; replacements drawn from the top or from the whole class instead of the middle; the
  percent change divided by the new count; the department's ranking read in reverse.
- A second run from a clean copy in a new folder gave identical output files.
A second check by a new agent (29 December 2026) wrote its own replacement exercise before reading this code: on the
same predictions it gives the same exact expected change (-24.687213 and -4.968278 percent on made-up data) and the
same medians. Two more planted errors were caught (predictions attached to the wrong officers; class-level changes
averaged instead of pooled). One was not: running the exercise on the training officers with in-sample predictions
passes every check, so the test set must be checked by eye on the real data.

## 5. What it does not do
It gives no number of the study: it has never run on the officer records. It does not cover the other seven outcomes'
figures in detail (the code runs on any of them by the switch `outcome_label`), the precision tests of appendix Table 4,
the task-confounding tests of appendix Table 6, or the teacher tenure application (Figure 2), whose data need a
confidential use agreement too. It uses scikit-learn's gradient boosting; the authors' software is not named, and
another implementation with the same settings would give somewhat different predictions.

## 6. Choices the paper does not state
Each is a switch in `code/settings.py`, listed with its place in the paper in `out/choices.tsv`; the reasons are in
`log/frozen.txt`, written before any code ran.
- Middle range of Figure 1: 66 percent, centered (positions between the 17th and 83rd percentiles of the class's
  ranking). The article does not name it. Appendix Table 5 gives the department's ranking +0.019 only at 66 percent,
  which agrees with the article's +1.92 percent; the machine learning value, -0.048, is the same at 50 and 66 percent.
  This range was chosen by matching a printed result, not read from the paper's words: neither the article nor the
  appendix says which range Figure 1 uses.
- Share of officers in the test set: one half, simple random split. The paper does not print it. One half fits the
  number of observations, about 195, of the appendix's stacked test of the top decile of both rankings. That number
  fits equally the top decile of all 1,949 officers, so the share is our reading and stays open.
- The replacement exercise runs on the test set, for both rankings, so they compare the same officers.
- Grid of the cross-validation: 100, 300 or 600 trees; learning rate 0.005, 0.01 or 0.05; 2, 4 or 8 terminal nodes; half
  of the training data sampled in each iteration; scored by log loss.
- Blanks in a predictor: the training-set median plus a 0/1 flag. The paper does not describe missing values.
- Number removed in a class: a tenth of its officers, rounded half up, at least one. Ties are broken by officer id.
- The department's rank: a higher rank number is a worse applicant.
- Interval: 2.5th and 97.5th percentiles of the 1,000 draws. Seeds: 2016.

## 7. How to get the data
The officer records are Part 1 ("Academy and Background Data") of "Supporting Police Integrity in the Philadelphia
[Pennsylvania] Police Department, 1991-1998 and 2000" by Jack R. Greene and Alex R. Piquero, held by the National
Archive of Criminal Justice Data at ICPSR as study 3977 (https://doi.org/10.3886/ICPSR03977). The authors obtained it
under a restricted use agreement; their package says the same route is open to others. Nothing was obtained here. The
real column names are in the archive's codebook, which was not seen; `columns.tsv` maps them to the roles the code uses
(id, class, department rank, race, predictor, outcome, with the appendix's labels).

## 8. How to run it
Python 3.11 with numpy 1.26, pandas 2.2, scikit-learn 1.6 and PyMuPDF (only for the made-up file).
- Made-up data and all checks: `python3 code/run_all.py <folder with the appendix PDF> --made-up` (about 20 seconds).
- Real data: put `officers.csv` and `columns.tsv` in a folder, run `python3 code/run_all.py <that folder>`, then
  `python3 test/compare_targets.py out` to compare with the printed numbers (rule: within 4 percent, same direction,
  and rounds to the printed digits).

## 9. Files
original/: nothing; the authors published no code and their package holds only a note on data access.
improved/: `code/` (chain, settings, made-up file, one command), `test/` (checks, planted errors, printed targets and
their comparison), `out/` (results and checks on made-up data, the list of choices), `log/frozen.txt` (the note of
choices written before any run).

## Note of 29 December 2026: the 10 percent match rule

On 29 December 2026 the project lead changed the census project's match rule: a re-run number matches when it is within 10 percent of the printed number and in the same direction. The condition that it also round to the printed digits was dropped, and a printed bound is compared as the printed number. The rules for a match stated in this file are those in force when it was written (within 4 percent, and in some cases rounding to the printed digits). Under the new rule the level of this study, 3 of 6, does not change.
