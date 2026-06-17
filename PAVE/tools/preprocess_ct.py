from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from tqdm import tqdm


def resample_to_size(image: sitk.Image, size_xyz: tuple[int, int, int], is_label: bool) -> sitk.Image:
    original_size = np.array(image.GetSize(), dtype=np.float64)
    original_spacing = np.array(image.GetSpacing(), dtype=np.float64)
    new_size = np.array(size_xyz, dtype=np.int32)
    new_spacing = original_spacing * original_size / new_size
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize([int(x) for x in new_size])
    resampler.SetOutputSpacing([float(x) for x in new_spacing])
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    return resampler.Execute(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CT image/mask pairs to fixed-size NPZ.")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--label-dir", default=None)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--image-glob", default="*.nii.gz")
    parser.add_argument("--label-suffix", default=".nii.gz", help="Label filename suffix after case id.")
    parser.add_argument("--size", nargs=3, type=int, default=[160, 160, 120], help="Output size X Y Z from the paper.")
    parser.add_argument("--clip", nargs=2, type=float, default=[-1000, 400], help="CT HU clipping range.")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    label_dir = Path(args.label_dir) if args.label_dir else None
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for image_path in tqdm(sorted(image_dir.glob(args.image_glob)), desc="CT preprocess"):
        case = image_path.name.replace(".nii.gz", "").replace(".nii", "")
        image_itk = resample_to_size(sitk.ReadImage(str(image_path)), tuple(args.size), is_label=False)
        image = sitk.GetArrayFromImage(image_itk).astype(np.float32)
        image = np.clip(image, args.clip[0], args.clip[1])
        image = (image - args.clip[0]) / (args.clip[1] - args.clip[0])
        out = {"image": image.astype(np.float32)}

        if label_dir is not None:
            label_path = label_dir / f"{case}{args.label_suffix}"
            if label_path.exists():
                label_itk = resample_to_size(sitk.ReadImage(str(label_path)), tuple(args.size), is_label=True)
                out["label"] = (sitk.GetArrayFromImage(label_itk) > 0).astype(np.uint8)
        np.savez_compressed(output_root / f"{case}.npz", **out)


if __name__ == "__main__":
    main()
