"""Run every experiment in the final report, in order.

    python run_all.py              # everything
    python run_all.py --skip-svm   # CNN runs + analysis only
    python run_all.py --only main no_specaug   # selected CNN runs only

Steps: SVM experiments (CPU, a few minutes) -> 8 CNN trainings (GPU if
available) -> analysis + figures. Each CNN run whose results/cnn_<tag>.json
already exists is skipped, so the script can be restarted after a crash.
Logs go to results/log_<tag>.txt.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

RUNS = {
    "main":       [],
    "no_weights": ["--no-weights"],
    "no_specaug": ["--no-specaug"],
    "clip1s":     ["--clip", "1.0"],
    "noise_aug":  ["--noise-aug"],
    "random":     ["--split", "random"],
    "main_s1":    ["--seed", "1"],
    "main_s2":    ["--seed", "2"],
}
COMMON = ["--epochs", "40", "--patience", "8"]


def run(args, log):
    t = time.time()
    print(f"-> {' '.join(args)}  (log: {log.name})", flush=True)
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, *args], cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    tail = log.read_text().strip().splitlines()[-3:]
    print("   " + "\n   ".join(tail) + f"\n   [{(time.time() - t) / 60:.1f} min, exit {r.returncode}]",
          flush=True)
    if r.returncode:
        sys.exit(f"failed: see {log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-svm", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()

    if not a.skip_svm and not (RESULTS / "svm.json").exists():
        run(["svm_experiments.py"], RESULTS / "log_svm.txt")
    for tag, extra in RUNS.items():
        if a.only and tag not in a.only:
            continue
        if (RESULTS / f"cnn_{tag}.json").exists():
            print(f"skip {tag} (done)")
            continue
        run(["cnn.py", "--tag", tag, *extra, *COMMON], RESULTS / f"log_{tag}.txt")
    run(["analysis.py"], RESULTS / "log_analysis.txt")
    print(f"done. summary in {RESULTS / 'log_analysis.txt'}, figures in ../Final Report/figures/")


if __name__ == "__main__":
    main()
