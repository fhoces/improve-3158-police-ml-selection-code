"""Checks of the chain on made-up files, and planted errors that the checks must catch.

  python3 -I test/test_chain.py <made-up data folder> <checks.txt> [<ML summary json> <PPD summary json>]

Each planted error is a one-line change in a copy of code/chain.py, loaded as a separate module; the check that
should see it is run on the copy and must fail. No printed number of the paper is used here: no step of this
build runs on values the paper prints.
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import chain  # noqa: E402

TOL = 0.000005


def load_mutant(old, new):
    src = (ROOT / "code" / "chain.py").read_text()
    if src.count(old) != 1:
        raise SystemExit(f"planted error cannot be placed: '{old}' found {src.count(old)} times")
    d = Path(tempfile.mkdtemp())
    (d / "chain_mut.py").write_text(src.replace(old, new))
    spec = importlib.util.spec_from_file_location("chain_mut", d / "chain_mut.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------- hand example: the answer is known exactly
def hand_data():
    """Class 1: 10 officers, risk 100..109; class 2: 20 officers, risk 0..19.
    Class 1: riskiest (1 officer) has the outcome; middle 66 percent (positions 2..7) have none; positions 0, 1 have it.
    Class 2: riskiest two have it; middle (positions 3..16) all have it; others none.
    Status quo 3 + 16 = 19. Class 1 loses 1, gains 0; class 2 loses 2, gains 2. Change = -1/19 for every draw."""
    y1 = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    y2 = np.array([0, 0, 0] + [1] * 14 + [0, 1, 1])
    y = np.concatenate([y1, y2])
    risk = np.concatenate([np.arange(100, 110), np.arange(0, 20)]).astype(float)
    cls = np.array([1] * 10 + [2] * 20)
    return y, risk, cls


def check_hand(mod):
    y, risk, cls = hand_data()
    ch = mod.deselection(y, risk, cls, share=0.10, middle=0.66, within="class", n_boot=200, seed=1)
    want = -100.0 / 19
    got = float(np.median(ch))
    ok = abs(got - want) < TOL and float(ch.max() - ch.min()) < TOL
    return "hand example, within-class deselection (exact)", want, got, ok


def check_ppd_direction(mod):
    rank = np.arange(1, 11)  # 1 = best applicant
    top, _ = mod.top_and_middle(mod.ppd_risk(rank), 0.10, 0.66)
    return "PPD: the officer ranked last is the one removed", 10, int(rank[top][0]), int(rank[top][0]) == 10


def check_race(mod, data):
    df, roles = mod.load(data / "officers.csv", data / "columns.tsv")
    leak = [c for c in roles["race"] if c in roles["features"]]
    return "race column present in the file, not among predictors", 0, len(leak), (len(roles["race"]) == 1 and not leak)


def check_bootstrap_mean(mod):
    rng = np.random.default_rng(7)
    n = 900
    cls = rng.integers(1, 18, n)
    risk = rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(risk * 1.2 - 2.5))))
    ch = mod.deselection(y, risk, cls, 0.10, 0.66, "class", 20000, 3)
    sq = y.sum()
    exp_new = 0.0
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        top, mid = chain.top_and_middle(risk[idx], 0.10, 0.66)
        exp_new += len(top) * y[idx][mid].mean() - y[idx][top].sum()
    want = 100 * exp_new / sq
    got = float(ch.mean())
    return "bootstrap mean against the exact expectation (random file, 20,000 draws)", want, got, abs(got - want) < 0.15


def check_repeat(mod):
    y, risk, cls = hand_data()
    rng = np.random.default_rng(11)
    y = rng.binomial(1, 0.3, len(y))
    a = mod.deselection(y, risk, cls, 0.10, 0.66, "class", 500, 5)
    b = mod.deselection(y, risk, cls, 0.10, 0.66, "class", 500, 5)
    return "same seed, same draws", 0.0, float(np.abs(a - b).max()), float(np.abs(a - b).max()) < TOL


def main(argv):
    data, out = Path(argv[0]), Path(argv[1])
    rows, failed = [], 0

    def add(name, want, got, ok):
        nonlocal failed
        failed += 0 if ok else 1
        rows.append(f"{'PASSED' if ok else 'FAILED'}\t{name}\texpected {want}\tgot {got}")

    add(*check_hand(chain))
    add(*check_ppd_direction(chain))
    add(*check_race(chain, data))
    add(*check_bootstrap_mean(chain))
    add(*check_repeat(chain))

    import pandas as pd
    df = pd.read_csv(data / "officers.csv")
    add("made-up file: officers and classes", "1949 and 17", f"{len(df)} and {df['academy_class'].nunique()}",
        len(df) == 1949 and df["academy_class"].nunique() == 17)

    if len(argv) >= 4:
        ml, ppd = json.loads(argv[2]), json.loads(argv[3])
        add("made-up file with a built-in signal: ML ranking lowers the outcome count (median < 0)",
            "< 0", round(ml["median"], 4), ml["median"] < 0)
        add("made-up file: ML does better than the weakly informative made-up PPD rank",
            f"< {round(ppd['median'], 4)}", round(ml["median"], 4), ml["median"] < ppd["median"])
        add("interval holds the median", "lo <= median <= hi", f"{ml['lo']:.3f} {ml['median']:.3f} {ml['hi']:.3f}",
            ml["lo"] <= ml["median"] <= ml["hi"])

    planted = [
        ("a. race used as a predictor", 'feats = role("predictor")\n', 'feats = role("predictor") + role("race")\n',
         lambda m: check_race(m, data)),
        ("b. ranking pooled over classes", 'if within == "class":', 'if within == "never":', check_hand),
        ("c. replacements from the top, not the middle", "mid = order[(pct >= lo) & (pct <= hi)]",
         "mid = order[n - k:]", check_hand),
        ("c2. replacements from the whole class", "mid = order[(pct >= lo) & (pct <= hi)]", "mid = order", check_hand),
        ("d. percent change over the new count", "return 100.0 * (new - status_quo) / status_quo",
         "return 100.0 * (new - status_quo) / new", check_hand),
        ("e. PPD direction reversed", 'return rank if S.get("ppd_risk_direction")',
         'return -rank if S.get("ppd_risk_direction")', check_ppd_direction),
    ]
    for name, old, new, check in planted:
        res = check(load_mutant(old, new))
        caught = not res[3]
        add(f"planted error {name}: caught by '{res[0]}'", "check fails", res[2], caught)

    out.write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    print(f"{len(rows) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
