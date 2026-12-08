"""Build the committed synthetic traffic-sign dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_PATH
from src.generator import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the traffic sign dataset")
    parser.add_argument("--output", default=str(DATASET_PATH))
    parser.add_argument("--per-class-train", type=int, default=200)
    parser.add_argument("--per-class-test", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = build_dataset(
        per_class_train=args.per_class_train,
        per_class_test=args.per_class_test,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    print(f"wrote {len(data['x_train'])} train and {len(data['x_test'])} test images to {output}")
    print(f"classes: {np.bincount(data['y_train']).tolist()}")


if __name__ == "__main__":
    main()
