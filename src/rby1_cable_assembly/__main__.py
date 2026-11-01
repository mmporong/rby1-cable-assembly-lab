from __future__ import annotations

import argparse
import json
from pathlib import Path

from .layouts import generate_manifest, load_config, write_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate height-layout proposals; does not run Isaac or PPO.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, help="New JSON file; existing files are never overwritten.")
    args = parser.parse_args(argv)
    try:
        manifest = generate_manifest(load_config(args.config), seed=args.seed)
        if args.output is None:
            print(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            write_manifest(args.output, manifest)
            print(json.dumps({"output": str(args.output), "cases": manifest["case_count"],
                              "physics_admitted": False, "ppo_trained": False}))
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
