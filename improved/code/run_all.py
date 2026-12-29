"""One command for the whole chain.

  python3 code/run_all.py <inputs folder> [--made-up] [--out <folder>]

With the real data: <inputs folder> holds officers.csv (one row per officer) and columns.tsv (the column map:
role, column, label). With --made-up: <inputs folder> holds the publisher's appendix PDF (P2016_1029_app.pdf);
a made-up officer file is written from its Tables 1 and 2 and the chain runs on it, then the tests.
Made-up data never give a number of the study.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chain  # noqa: E402
import settings as S  # noqa: E402


def main(argv):
    if not argv or argv[0].startswith("-"):
        sys.exit(__doc__)
    inp = Path(argv[0])
    made_up = "--made-up" in argv
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else HERE.parent / "out"
    out.mkdir(parents=True, exist_ok=True)

    if made_up:
        pdf = inp / "P2016_1029_app.pdf"
        if not pdf.exists():
            sys.exit(f"STOP: {pdf.name} is missing from {inp}")
        data = out / "made-up"
        subprocess.run([sys.executable, "-I", str(HERE / "make_fake.py"), str(pdf), str(data)], check=True)
    else:
        data = inp
    for f in ("officers.csv", "columns.tsv"):
        if not (data / f).exists():
            sys.exit(f"STOP: {f} is missing from {data}")

    res = chain.run(data / "officers.csv", data / "columns.tsv")
    label = "MADE-UP DATA (not a number of the study)" if made_up else "officer file given"
    lines = [f"# {label}",
             "ranking\tmedian_pct_change\tlo_2.5\thi_97.5\tmean",
             *[f"{k}\t{v['median']:.4f}\t{v['lo']:.4f}\t{v['hi']:.4f}\t{v['mean']:.4f}"
               for k, v in (("ML", res["ml"]), ("PPD", res["ppd"]))]]
    (out / "result.tsv").write_text("\n".join(lines) + "\n")
    (out / "run.json").write_text(json.dumps(
        {k: res[k] for k in ("best_params", "n_train", "n_test", "test_outcome_count")}
        | {"outcome": res["roles"]["outcome"], "n_features": len(res["features_used"])}, indent=1))
    with open(out / "choices.tsv", "w") as f:
        f.write("switch\tvalue\tplace_in_paper\treason\n")
        for k, (v, place, why) in S.SETTINGS.items():
            f.write(f"{k}\t{v}\t{place}\t{why}\n")
    print("\n".join(lines))
    print("chosen settings:", res["best_params"])

    if made_up:
        r = subprocess.run([sys.executable, "-I", str(HERE.parent / "test" / "test_chain.py"), str(data),
                            str(out / "checks.txt"), json.dumps(res["ml"]), json.dumps(res["ppd"])])
        if r.returncode != 0:
            sys.exit("CHECKS FAILED: see checks.txt")


if __name__ == "__main__":
    main(sys.argv[1:])
