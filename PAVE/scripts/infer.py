from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pavl.models.pavl import PAVLModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Preprocessed NPZ with key image.")
    parser.add_argument("--output", required=True, help="Output NPZ path for prediction.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PAVLModel(**cfg["model"]).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt.get("teacher", ckpt.get("student", ckpt)), strict=False)
    model.eval()

    arr = np.load(args.input)
    image = torch.from_numpy(arr["image"][None, None].astype(np.float32)).to(device)
    with torch.no_grad():
        pred = model(image)["logits"].argmax(dim=1).cpu().numpy()[0].astype(np.uint8)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, prediction=pred)


if __name__ == "__main__":
    main()
