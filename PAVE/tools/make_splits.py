from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create semi-supervised manifest JSON from preprocessed NPZ files.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train", type=int, default=None, help="Number of training cases. If omitted, use split ratios.")
    parser.add_argument("--val", type=int, default=None)
    parser.add_argument("--test", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--labeled-ratio", type=float, default=0.2, choices=[0.1, 0.2, 1.0])
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    random.seed(args.seed)
    files = sorted(Path(args.data_root).glob("*.npz"))
    random.shuffle(files)
    n = len(files)
    if args.train is not None and args.val is not None and args.test is not None:
        n_train, n_val, n_test = args.train, args.val, args.test
    else:
        n_train = int(n * args.train_ratio)
        n_val = int(n * args.val_ratio)
        n_test = n - n_train - n_val

    train_files = files[:n_train]
    val_files = files[n_train : n_train + n_val]
    test_files = files[n_train + n_val : n_train + n_val + n_test]
    labeled_n = max(1, int(round(len(train_files) * args.labeled_ratio)))
    labeled_set = set(train_files[:labeled_n])

    def item(path: Path, labeled: bool) -> dict:
        return {"case": path.stem, "image": str(path.resolve()), "labeled": labeled}

    manifest = {
        "train": [item(p, p in labeled_set) for p in train_files],
        "val": [item(p, True) for p in val_files],
        "test": [item(p, True) for p in test_files],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.output}: train={len(train_files)}, labeled={labeled_n}, val={len(val_files)}, test={len(test_files)}")


if __name__ == "__main__":
    main()
