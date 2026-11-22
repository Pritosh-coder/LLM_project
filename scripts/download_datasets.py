"""Download configured benchmark splits and verify revisions/counts."""

import argparse

from code_watermarking.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation.yaml")
    args = parser.parse_args()
    load_config(args.config)
    parser.exit(2, "TODO: Download configured benchmark splits and verify revisions/counts. This command is not implemented.\n")


if __name__ == "__main__":
    main()
