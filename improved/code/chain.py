"""From the officer file to the change in shootings (article p. 125, Figure 1; appendix A sections 3 and 4.3).

Steps:
1. load the officer file through the column map (roles: id, class, ppd_rank, race, predictor, outcome);
2. split the officers at random into a training and a test set;
3. fit stochastic gradient boosting on the training set, T, gamma and K chosen by five-fold cross-validation;
4. predict the risk of each test officer;
5. in each academy class, remove the riskiest tenth and replace them with draws (with replacement) from the middle
   of the same ranking; percent change in the number of officers with the outcome, 1,000 times; median and interval;
6. the same exercise with the PPD's own ranking.
"""
import math

import numpy as np
import pandas as pd

import settings as S


# ---------- step 1
def load(officers_csv, columns_tsv):
    df = pd.read_csv(officers_csv)
    cmap = pd.read_csv(columns_tsv, sep="\t")
    missing = [c for c in cmap["column"] if c not in df.columns]
    if missing:
        raise SystemExit(f"STOP: columns named in the column map are not in the file: {missing[:5]}")
    role = lambda r: cmap.loc[cmap["role"] == r, "column"].tolist()
    out_lab = S.get("outcome_label")
    hit = cmap[(cmap["role"] == "outcome") & (cmap["label"].str.strip() == out_lab)]
    if len(hit) != 1:
        raise SystemExit(f"STOP: outcome '{out_lab}' not found once in the column map")
    # officer id order, so that ties are broken by officer id (log/frozen.txt, choice 12) whatever the file order
    df = df.sort_values(role("id")[0], kind="stable").reset_index(drop=True)
    feats = role("predictor")
    if not S.get("exclude_race"):
        feats = feats + role("race")
    return df, {
        "id": role("id")[0], "class": role("class")[0], "ppd_rank": role("ppd_rank")[0],
        "race": role("race"), "features": feats, "outcome": hit["column"].iloc[0],
    }


# ---------- step 2
def split(df, test_share, seed):
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(df), bool)
    is_test[rng.permutation(len(df))[: int(round(test_share * len(df)))]] = True
    return df[~is_test].copy(), df[is_test].copy()


# ---------- steps 3 and 4
def prepare(train, test, feats):
    """Training-set medians fill blanks; a 0/1 flag for each predictor with a blank in the training set."""
    Xtr, Xte = train[feats].astype(float).copy(), test[feats].astype(float).copy()
    med = Xtr.median()
    flags = [c for c in feats if Xtr[c].isna().any() or Xte[c].isna().any()]
    for c in flags:
        Xtr[c + "__blank"] = Xtr[c].isna().astype(float)
        Xte[c + "__blank"] = Xte[c].isna().astype(float)
    return Xtr.fillna(med).fillna(0.0), Xte.fillna(med).fillna(0.0)


def fit_predict(train, test, feats, y_col, n_jobs=2):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    Xtr, Xte = prepare(train, test, feats)
    gb = GradientBoostingClassifier(loss="log_loss", subsample=S.get("subsample"), random_state=S.get("seed_model"))
    grid = {"n_estimators": S.get("grid_n_estimators"), "learning_rate": S.get("grid_learning_rate"),
            "max_leaf_nodes": S.get("grid_max_leaf_nodes"), "max_depth": [None]}
    cv = StratifiedKFold(S.get("cv_folds"), shuffle=True, random_state=S.get("seed_model"))
    search = GridSearchCV(gb, grid, scoring=S.get("cv_scoring"), cv=cv, n_jobs=n_jobs)
    search.fit(Xtr, train[y_col].astype(int))
    return search.predict_proba(Xte)[:, 1], search.best_params_, list(Xtr.columns)


# ---------- step 5
def n_deselect(n, share):
    return max(1, int(math.floor(share * n + 0.5)))


def groups(risk, cls, within):
    """Index arrays of the groups inside which officers are ranked."""
    if within == "class":
        return [np.flatnonzero(cls == c) for c in np.unique(cls)]
    return [np.arange(len(risk))]


def top_and_middle(risk_g, share, middle):
    """Positions (in the group) of the riskiest `share` and of the middle `middle` of the ranking.
    Ranking ascending by risk, ties kept in file order; position i has percentile (i + 0.5) / n."""
    n = len(risk_g)
    order = np.argsort(risk_g, kind="stable")
    k = n_deselect(n, share)
    pct = (np.arange(n) + 0.5) / n
    lo, hi = (1 - middle) / 2, (1 + middle) / 2
    mid = order[(pct >= lo) & (pct <= hi)]
    return order[n - k:], mid


def deselection(y, risk, cls, share, middle, within, n_boot, seed):
    """Percent change in the pooled count of officers with the outcome, one value per bootstrap draw."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    status_quo = y.sum()
    if status_quo <= 0:
        raise SystemExit("STOP: no officer with the outcome in this sample")
    new = np.full(n_boot, status_quo)
    for idx in groups(np.asarray(risk), np.asarray(cls), within):
        top, mid = top_and_middle(np.asarray(risk)[idx], share, middle)
        y_top, y_mid = y[idx][top], y[idx][mid]
        draws = rng.choice(y_mid, size=(n_boot, len(top)), replace=True).sum(axis=1)
        new += draws - y_top.sum()
    return 100.0 * (new - status_quo) / status_quo


def summarize(changes):
    lo, hi = S.get("interval")
    return {"median": float(np.median(changes)), "lo": float(np.percentile(changes, lo)),
            "hi": float(np.percentile(changes, hi)), "mean": float(np.mean(changes))}


def ppd_risk(rank):
    rank = np.asarray(rank, float)
    return rank if S.get("ppd_risk_direction") == "higher_rank_is_riskier" else -rank


# ---------- all steps
def run(officers_csv, columns_tsv, n_jobs=2):
    df, roles = load(officers_csv, columns_tsv)
    train, test = split(df, S.get("test_share"), S.get("seed_split"))
    pred, best, used = fit_predict(train, test, roles["features"], roles["outcome"], n_jobs=n_jobs)
    sample = test if S.get("exercise_sample") == "test" else df
    y, cls = test[roles["outcome"]].to_numpy(), test[roles["class"]].to_numpy()
    args = dict(share=S.get("deselect_share"), middle=S.get("middle_range"), within=S.get("middle_within"),
                n_boot=S.get("n_boot"), seed=S.get("seed_boot"))
    ml = summarize(deselection(y, pred, cls, **args))
    ppd = summarize(deselection(sample[roles["outcome"]].to_numpy(), ppd_risk(sample[roles["ppd_rank"]]),
                                sample[roles["class"]].to_numpy(), **args))
    return {"ml": ml, "ppd": ppd, "best_params": best, "features_used": used, "roles": roles,
            "n_train": len(train), "n_test": len(test), "test_outcome_count": int(y.sum()),
            "test_ids": test[roles["id"]].tolist(), "pred": pred}
