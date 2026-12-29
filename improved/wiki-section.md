## Improvement log (2026-12-29)

- Search (3 requests): GitHub (two title queries) none; DataCite only the known package 113448 and the source data ICPSR 3977 and 34414. The 3977 codebook is behind icpsr.umich.edu (refuses scripts), so real column names are unknown.
- Gate: passes as 1892 and 3485. The replacement step is stated (appendix 4.3, Table 5); only parameters are missing (training share, grid, seed, bounds of "the middle").
- Built (route 3): Python code from one row per officer to Figure 1: random split, stochastic gradient boosting tuned by five-fold cross-validation, within-class removal of the riskiest tenth, replacement from the middle with 1,000 draws, median and interval; the same for the department's ranking. Race left out.
- Middle range frozen at 66 percent: appendix Table 5 gives the department's +0.019 only there, as the article's +1.92; the ML value -0.048 is the same at 50 and 66.
- Test share frozen at one half (appendix 4.2 N about 195 fits two top deciles of a half sample). 13 switches in code/settings.py.
- Made-up file (1,949 officers, 17 classes, 81 predictors, 8 outcomes, names and means read from appendix Tables 1 and 2 at run time, blanks). Checks 15 of 15: exact hand example (-5.263158), bootstrap mean against exact expectation, six planted errors caught (race used, pooled ranking, top or whole-class replacements, wrong denominator, reversed department rank). Clean-copy rerun identical.
- Printed targets only in test/targets.tsv with test/compare_targets.py, for a run on the real data.
- Level 4, mark "our code, never run on the authors' data". Not covered: Tables 4 and 6 of the appendix, the teacher application (Figure 2).

## Second check (2026-12-29)

- Checker (Claude Opus 5.5), new agent. Own exercise written from the article, the appendix, log/frozen.txt and the made-up file before opening the code (mine.txt, clock from date). On the builder's predictions it gives the same exact expected change (-24.687213 and -4.968278 percent, made-up data) and the same medians (-25.0, -5.7692).
- Clean copy: made-up file, result.tsv, run.json and checks.txt byte for byte identical; 15 of 15.
- Planted by the checker: predictions attached to the wrong officers (caught: the made-up signal checks give 0.0); class-level changes averaged instead of pooled (caught by the hand example and the bootstrap mean). Not caught: the exercise run on the training officers with in-sample predictions (all 15 pass, ML -78.6); written in the report.
- Middle range 66 percent: chosen by matching a printed result (the PPD +0.019 of appendix Table 5 against the article's +1.92), not the paper's words; the report and out/choices.tsv now say so plainly.
- Test share one half: our reading. "N about 195" (appendix 4.2) fits two top deciles of a half and equally the top decile of all 1,949 officers. Diagnostic: Table 5's shooting values are whole steps of 1/104 or half steps of 1/52, so both stay open.
- Learner (scikit-learn boosting), grid, blank filling and the 81 predictors without race: the learner and blank rules are our reading; race out is the paper's word. Gate as 1892 and 3485: the steps are stated, only their parameters are missing.
- Fixed: ties now go by officer id as frozen (the code used file order: a shuffled made-up file gave ML -11.5 before the fix, -25.0 after, as unshuffled); five fixed-in-code choices added to out/choices.tsv (learner, split, rounding, middle bounds, blank flags). Main made-up numbers unchanged.
- Diagnostic: the printed intervals (-8.82 to -0.20; -3.87 to 7.71) are not percentiles of whole counts out of 52 or 104, so the authors' interval method is probably not the percentile one we freeze; side numbers only.
- Passed at 4, mark "our code, never run on the authors' data". Not public: inputs/P2016_1029_app.pdf, log/run-made-up.log (a local path).
