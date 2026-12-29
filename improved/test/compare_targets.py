"""Compare a run on the real officer file with the numbers printed in the article (test/targets.tsv).

  python3 -I test/compare_targets.py <out folder>

Match rule (log/frozen.txt): within 4 percent in levels and the same direction, AND rounds to the printed digits.
Use only after a run on the real data; on made-up data every line is a miss by design.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main(out):
    res = pd.read_csv(Path(out) / "result.tsv", sep="\t", comment="#")
    if "MADE-UP" in (Path(out) / "result.tsv").read_text().splitlines()[0]:
        print("NOTE: this result comes from made-up data; a comparison with printed numbers means nothing.")
    col = {"median": "median_pct_change", "lo": "lo_2.5", "hi": "hi_97.5"}
    tg = pd.read_csv(HERE / "targets.tsv", sep="\t", dtype=str)
    for _, t in tg.iterrows():
        got = float(res.loc[res["ranking"] == t["ranking"], col[t["statistic"]]].iloc[0])
        want = float(t["printed"])
        decimals = len(str(t["printed"]).split(".")[1]) if "." in str(t["printed"]) else 0
        ok = abs(got - want) <= 0.04 * abs(want) and (got > 0) == (want > 0) and round(got, decimals) == round(want, decimals)
        print(f"{'MATCH' if ok else 'MISS'}\t{t['ranking']} {t['statistic']} ({t['role']})\tprinted {want}\tours {got:.4f}\t{t['place']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / "out")
