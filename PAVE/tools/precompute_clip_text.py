from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute CLIP text embeddings for EFCLIP.")
    parser.add_argument("--classes", nargs="+", required=True, help="Class names, e.g. background tumor.")
    parser.add_argument("--prompt", default="A medical scan showing a {}.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    args = parser.parse_args()

    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained, device=device)
    tokenizer = open_clip.get_tokenizer(args.model)
    texts = [args.prompt.format(cls) for cls in args.classes]
    tokens = tokenizer(texts).to(device)
    model.eval()
    with torch.no_grad():
        embeddings = F.normalize(model.encode_text(tokens).float(), dim=1).cpu()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"class_names": args.classes, "prompt": args.prompt, "text_embeddings": embeddings}, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
