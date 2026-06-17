from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from tqdm import tqdm


def read_nii(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess BraTS2019 FLAIR volumes to NPZ.")
    parser.add_argument("--input-root", required=True, help="BraTS root containing case folders.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--flair-suffix", default="_flair.nii.gz")
    parser.add_argument("--seg-suffix", default="_seg.nii.gz")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    cases = sorted([p for p in input_root.rglob("*") if p.is_dir() and list(p.glob(f"*{args.flair_suffix}"))])
    for case_dir in tqdm(cases, desc="BraTS preprocess"):
        flair_path = next(case_dir.glob(f"*{args.flair_suffix}"))
        seg_paths = list(case_dir.glob(f"*{args.seg_suffix}"))
        image = read_nii(flair_path)
        out = {"image": image.astype(np.float32)}
        if seg_paths:
            seg = read_nii(seg_paths[0]).astype(np.int64)
            out["label"] = (seg > 0).astype(np.uint8)
        np.savez_compressed(output_root / f"{case_dir.name}.npz", **out)


if __name__ == "__main__":
    main()
