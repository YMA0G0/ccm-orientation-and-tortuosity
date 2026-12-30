#!/usr/bin/env python3
"""Run the full CCM coherence pipeline in pre-registered order.

  python3 run_all.py --config config.yaml [--steps audit,tests,features,reliability,clinical,redteam]

Each stage is implemented in src/ by the responsible agent; stages 5-6 refuse to
run unless results/gate.json says the gate passed.
"""
import argparse
import importlib
import os
import sys

import yaml

HERE = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, HERE)

STAGES = {
    "audit": "src.audit",            # step 1
    "tests": None,                   # step 2 (pytest)
    "features": "src.run_features",  # step 2/4: per-image features + null (blind)
    "reliability": "src.reliability",  # step 4 + gate
    "clinical": "src.clinical",      # step 5
    "redteam": "src.redteam",        # step 6
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--steps", default=",".join(STAGES))
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    os.chdir(HERE)
    for step in args.steps.split(","):
        print(f"=== {step} ===", flush=True)
        if step == "tests":
            import pytest
            rc = pytest.main(["-q", os.path.join(HERE, "tests")])
            if rc != 0:
                sys.exit(f"tests failed (rc={rc})")
            continue
        mod = importlib.import_module(STAGES[step])
        mod.main(cfg)


if __name__ == "__main__":
    main()
