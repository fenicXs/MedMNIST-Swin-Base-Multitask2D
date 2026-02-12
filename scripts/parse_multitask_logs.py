#!/usr/bin/env python3
"""Parse multi-task logs and compute mean±std for AVG AUC/ACC.

Expected log lines (printed by this repo):
  AVG  | auc=0.8123 | acc=0.9234
  TEST | avg_auc=0.8123 | avg_acc=0.9234

We extract the last 'TEST | avg_auc=' or last 'AVG  | auc=' if TEST not present.
"""

from __future__ import annotations
import argparse
import glob
import re
from pathlib import Path
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--glob", type=str, required=True, help="Glob for logs, e.g. 'runs/*/train.log'")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(glob.glob(args.glob))
    if not paths:
        raise SystemExit(f"No logs matched: {args.glob}")

    aucs = []
    accs = []
    used = []

    for p in paths:
        txt = Path(p).read_text()

        m = re.findall(r"TEST\s*\|\s*avg_auc=([0-9.]+)\s*\|\s*avg_acc=([0-9.]+)", txt)
        if m:
            auc, acc = map(float, m[-1])
            aucs.append(auc); accs.append(acc); used.append(p)
            continue

        m2 = re.findall(r"AVG\s*\|\s*auc=([0-9.]+)\s*\|\s*acc=([0-9.]+)", txt)
        if m2:
            auc, acc = map(float, m2[-1])
            aucs.append(auc); accs.append(acc); used.append(p)

    if not aucs:
        raise SystemExit("No matching AVG/TEST lines found.")

    aucs = np.asarray(aucs, dtype=float)
    accs = np.asarray(accs, dtype=float)

    def mean_std(x: np.ndarray) -> tuple[float, float]:
        if x.size == 1:
            return float(x.mean()), 0.0
        return float(x.mean()), float(x.std(ddof=1))

    m_auc, s_auc = mean_std(aucs)
    m_acc, s_acc = mean_std(accs)

    print("Parsed logs:")
    for p, a, c in zip(used, aucs, accs):
        print(f"  {p}: avg_auc={a:.4f}, avg_acc={c:.4f}")
    print()
    print(f"AVG AUC mean±std (n={len(aucs)}): {m_auc:.4f} ± {s_auc:.4f}")
    print(f"AVG ACC mean±std (n={len(accs)}): {m_acc:.4f} ± {s_acc:.4f}")


if __name__ == "__main__":
    main()
