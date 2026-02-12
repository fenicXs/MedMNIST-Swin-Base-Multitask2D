#!/usr/bin/env python3
"""Create per-seed copies of a YAML config with unique run.name and run.seed."""

from __future__ import annotations
import argparse
import copy
from pathlib import Path
import yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=str, required=True, help="Base config yaml")
    p.add_argument("--out_dir", type=str, default="configs/generated", help="Output directory")
    p.add_argument("--seeds", type=int, nargs="+", required=True, help="Seeds, e.g. --seeds 42 43 44")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base = Path(args.base)
    cfg0 = yaml.safe_load(base.read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_name = cfg0["run"]["name"]

    for s in args.seeds:
        cfg = copy.deepcopy(cfg0)
        cfg["run"]["seed"] = int(s)
        cfg["run"]["name"] = f"{base_name}_seed{s}"

        out_path = out_dir / f"{base.stem}_seed{s}.yaml"
        out_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
