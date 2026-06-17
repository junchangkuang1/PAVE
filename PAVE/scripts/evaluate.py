from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pavl.data.dataset import SemiSupervisedNPZDataset
from pavl.models.pavl import PAVLModel
from pavl.utils.metrics import dice_score, hd95, jaccard_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = SemiSupervisedNPZDataset(cfg["data"]["manifest"], args.split, tuple(cfg["data"]["patch_size"]), training=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    model = PAVLModel(**cfg["model"]).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt.get("teacher", ckpt.get("student", ckpt)), strict=False)
    model.eval()

    rows = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"evaluate {args.split}"):
            image = batch["image"].to(device)
            label = batch["label"].numpy()[0]
            pred = model(image)["logits"].argmax(dim=1).cpu().numpy()[0]
            rows.append(
                {
                    "case": batch["case"][0],
                    "dice": dice_score(pred, label),
                    "jaccard": jaccard_score(pred, label),
                    "hd95": hd95(pred, label),
                }
            )
    for key in ["dice", "jaccard", "hd95"]:
        vals = np.array([r[key] for r in rows], dtype=float)
        print(f"{key}: {np.nanmean(vals):.4f} +/- {np.nanstd(vals):.4f}")


if __name__ == "__main__":
    main()
