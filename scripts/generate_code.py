"""Generate watermarked and control code."""

import argparse

from code_watermarking.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()
    load_config(args.config)
    parser.exit(2, "TODO: Generate watermarked and control code. This command is not implemented.\n")


if __name__ == "__main__":
    main()
