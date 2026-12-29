"""Every choice the paper leaves open, as a named switch with its place in the paper (see log/frozen.txt).

Article: American Economic Review Papers and Proceedings 106(5), 2016, pp. 124-127.
Appendix: the publisher's supplemental appendix of January 11, 2016 (Appendix A, police hiring).
"""

SETTINGS = {
    # switch: (value, place in the paper, why this value)
    "outcome_label": ("Police Shootings (ever)", "article p. 125 and Figure 1; appendix Table 1",
                      "the headline outcome; found in the column map by its label"),
    "middle_range": (0.66, "article p. 125 ('middle segment'); appendix 4.3, Table 5, Figures 1 to 3",
                     "chosen by matching a printed result, not by the paper's words: only the 66 percent column of Table 5 gives the PPD value (+0.019) that the article prints (+1.92)"),
    "middle_within": ("class", "appendix 4.3 ('in each academy class')", "option: 'pooled'"),
    "deselect_share": (0.10, "article p. 125 ('bottom decile'); appendix 4.3", "stated"),
    "test_share": (0.5, "article p. 125 ('randomly divide the data into a training and test set')",
                   "our reading; share not printed; appendix 4.2 N about 195 fits two top deciles of a half sample, and equally the top decile of all 1,949 officers"),
    "exercise_sample": ("test", "article p. 125", "out-of-sample predictions; PPD exercise on the same officers"),
    "subsample": (0.5, "appendix 3 ('randomly sampling a subset of the data in each iteration')",
                  "Friedman's and R gbm's default bag fraction"),
    "cv_folds": (5, "article p. 125; appendix 3", "stated"),
    "grid_n_estimators": ([100, 300, 600], "appendix 3 (T)", "grid not printed"),
    "grid_learning_rate": ([0.005, 0.01, 0.05], "appendix 3 (gamma)", "grid not printed"),
    "grid_max_leaf_nodes": ([2, 4, 8], "appendix 3 (K terminal nodes)", "grid not printed"),
    "cv_scoring": ("neg_log_loss", "appendix 3 (Bernoulli deviance)", "the model's own loss"),
    "missing": ("median_plus_indicator", "not described", "training-set median and a 0/1 blank flag"),
    "exclude_race": (True, "article p. 125; appendix 2.2", "stated rule, not a choice"),
    "ppd_risk_direction": ("higher_rank_is_riskier", "article p. 125 ('bottom-decile officers')",
                           "rank 1 = best applicant; direction of the code not printed"),
    "ties": ("officer id order", "not described", "stable sort after sorting the file by officer id"),
    # fixed in code/chain.py, not switches; listed so that out/choices.tsv names every choice
    "learner": ("scikit-learn GradientBoostingClassifier, loss log_loss", "appendix 3 (stochastic gradient boosting)",
                "the authors' software is not named; fixed in code"),
    "split_method": ("simple random over officers, round(test_share x n) in the test set", "article p. 125",
                     "not stratified by class or outcome; fixed in code"),
    "deselect_rounding": ("floor(0.1 x n + 0.5), at least 1", "not printed", "fixed in code"),
    "middle_rule": ("position i of n has percentile (i + 0.5) / n; middle = percentiles 17 to 83, bounds included",
                    "appendix 4.3 ('middle X percent')", "centring and bounds not printed; fixed in code"),
    "blank_flags": ("a flag for each predictor with a blank in the training or the test set; all-blank columns filled with 0",
                    "not described", "fixed in code"),
    "n_boot": (1000, "appendix 4.3", "stated"),
    "interval": ((2.5, 97.5), "article p. 125 (95 percent interval)", "percentile method; not printed"),
    "seed_split": (2016, "not printed", "any fixed seed"),
    "seed_model": (2016, "not printed", "any fixed seed"),
    "seed_boot": (2016, "not printed", "any fixed seed"),
}


def get(name):
    return SETTINGS[name][0]
