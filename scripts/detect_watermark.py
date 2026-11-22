"""Score code with the configured watermark detector."""

import argparse

from code_watermarking.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/watermark.yaml")
    args = parser.parse_args()
    load_config(args.config)
    parser.exit(2, "TODO: Score code with the configured watermark detector. This command is not implemented.\n")


if __name__ == "__main__":
    main()
