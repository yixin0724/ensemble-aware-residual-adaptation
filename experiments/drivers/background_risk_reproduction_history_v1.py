"""Run the unchanged historical worker with an explicit replay memory policy."""
import argparse
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))
from rebuild_historical import main as rebuild
from background_risk_reproduction_resources_v1 import memory_scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "site", "output", "expected-panel-sha256", "memory-policy"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    args = parser.parse_args()
    with memory_scope(args.memory_policy):
        rebuild(args.panel, args.site, args.horizon, args.output, args.expected_panel_sha256)


if __name__ == "__main__":
    main()
