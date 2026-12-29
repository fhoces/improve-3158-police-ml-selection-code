"""Write a made-up officer file that looks like the one the authors describe.

Usage: python3 code/make_fake.py <appendix pdf> <output folder> [seed]

The names, means and standard deviations of the predictors and outcomes are read at run time from appendix
Tables 1 and 2 of the paper (the publisher's supplemental appendix), never typed here. The file has one row per
officer: an id, the academy class (17 classes, 1,949 officers), the PPD's rank of the applicant within its class,
the predictors, race, and the eight outcome indicators. A few predictors get blanks. The outcomes depend on a
handful of predictors and on the class (older classes are observed longer), so a model has something to find.
Made-up data never give a number of the study.
"""
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


def _num(s):
    try:
        return float(s)
    except ValueError:
        return None


def read_table(pdf, header):
    """Rows (label, mean, sd) of every appendix page whose first line is `header`."""
    import fitz  # PyMuPDF

    rows = []
    doc = fitz.open(pdf)
    for page in doc:
        lines = [l.strip() for l in page.get_text().split("\n") if l.strip()]
        if not lines or lines[0] != header:
            continue
        lines = lines[3:]  # header, Mean, SD
        i = 0
        while i + 2 < len(lines):
            lab, m, s = lines[i], _num(lines[i + 1]), _num(lines[i + 2])
            if lab.startswith("TABLE"):
                break
            if m is None or s is None or _num(lab) is not None:
                i += 1
                continue
            rows.append((lab, m, s))
            i += 3
    if not rows:
        sys.exit(f"STOP: no table headed '{header}' found in {pdf}")
    return rows


def snake(label):
    s = unicodedata.normalize("NFKC", label).lower().replace("#", "n").replace("$", "usd")
    s = re.sub(r"\(1 ?= ?[^)]*\)", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s[:48].strip("_")


def main(pdf, outdir, seed=3158):
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    preds = read_table(pdf, "Predictors")
    outcomes = read_table(pdf, "Outcome Variables")

    # 17 classes of uneven size summing to 1,949 (the appendix gives only the total and the count of classes)
    n_total, n_class = 1949, 17
    w = rng.uniform(0.6, 1.4, n_class)
    sizes = np.floor(w / w.sum() * n_total).astype(int)
    sizes[: n_total - sizes.sum()] += 1
    cls = np.repeat(np.arange(1, n_class + 1), sizes)
    n = len(cls)

    df = pd.DataFrame({"officer_id": np.arange(100001, 100001 + n), "academy_class": cls})
    cols = []
    seen = set()
    for lab, m, s in preds:
        name = snake(lab)
        while name in seen:
            name += "_2"
        seen.add(name)
        binary = "1=" in lab.replace(" ", "") or (0 <= m <= 1 and s <= 0.51)
        if binary:
            x = rng.binomial(1, min(max(m, 0.0), 1.0), n).astype(float)
        elif lab.lower().startswith("age"):
            x = np.clip(np.round(rng.normal(m, s, n)), 19, 60)
        elif "usd" in name or "amount" in name:
            x = np.round(rng.gamma(0.5, max(m, 1) / 0.5, n), 2)
        else:  # counts and years
            x = np.clip(np.round(rng.normal(m, s, n)), 0, None)
        df[name] = x
        role = "race" if lab.lower().startswith("race") else "predictor"
        cols.append((role, name, lab))

    # blanks: a few predictors get 1 to 4 percent missing (the paper does not describe missing values)
    pred_names = [c[1] for c in cols if c[0] == "predictor"]
    for name in rng.choice(pred_names, 6, replace=False):
        df.loc[rng.random(n) < rng.uniform(0.01, 0.04), name] = np.nan

    # latent risk from a few predictors plus a class effect (older classes observed longer)
    z = np.zeros(n)
    signal = rng.choice(pred_names, 8, replace=False)
    for name in signal:
        v = df[name].fillna(df[name].median()).to_numpy()
        sd = v.std() if v.std() > 0 else 1.0
        z += rng.choice([-1, 1]) * 0.45 * (v - v.mean()) / sd
    z += 0.08 * (n_class - cls)  # class 1 oldest

    for lab, m, s in outcomes:
        name = snake(lab) or "outcome"
        # intercept chosen so that the share is near the table's mean
        lo, hi = -10.0, 10.0
        noise = rng.normal(0, 0.7, n)
        for _ in range(60):
            a = (lo + hi) / 2
            if (1 / (1 + np.exp(-(a + z + noise)))).mean() < m:
                lo = a
            else:
                hi = a
        p = 1 / (1 + np.exp(-(a + z + noise)))
        df[name] = rng.binomial(1, p)
        cols.append(("outcome", name, lab))

    # PPD rank within class, 1 = best applicant; weakly related to risk
    ppd_score = 0.15 * z + rng.normal(0, 1, n)
    df["ppd_rank_in_class"] = (
        pd.Series(ppd_score).groupby(df["academy_class"]).rank(method="first").astype(int).to_numpy()
    )

    df.to_csv(out / "officers.csv", index=False)
    colmap = pd.DataFrame(
        [("id", "officer_id", "officer id"), ("class", "academy_class", "academy class 1 to 17"),
         ("ppd_rank", "ppd_rank_in_class", "PPD rank of the applicant in its class")] + cols,
        columns=["role", "column", "label"],
    )
    colmap.to_csv(out / "columns.tsv", sep="\t", index=False)
    print(f"made-up file: {n} officers, {n_class} classes, {len(pred_names)} predictors, "
          f"{sum(c[0] == 'outcome' for c in cols)} outcomes -> {out / 'officers.csv'}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3158)
