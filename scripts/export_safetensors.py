"""Export a FWEM `.pt` checkpoint to Hugging Face safetensors format.

Usage:
  python scripts/export_safetensors.py /path/to/checkpoint ./fwem-hf-export
"""

import argparse
import json
from pathlib import Path

from fwem.checkpoint import export_safetensors


def main() -> None:
    """Converts a `.pt` checkpoint (or run directory) to `model.safetensors` + `config.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="Path to `best.pt`/`last.pt` or run directory.")
    parser.add_argument("out_dir", type=Path, help="Output directory for safetensors export.")
    parser.add_argument(
        "--repo-id",
        default="sdkyuan/FWEM-Qwen3.5-4B-v1",
        help="Target Hugging Face repository id for the generated README model card.",
    )
    parser.add_argument("--no-card", action="store_true", help="Skip writing README.md.")
    parser.add_argument("--no-verify", action="store_true", help="Skip bit-exact verification.")
    args = parser.parse_args()

    summary = export_safetensors(
        args.src,
        args.out_dir,
        repo_id=args.repo_id,
        write_card=not args.no_card,
        verify=not args.no_verify,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
