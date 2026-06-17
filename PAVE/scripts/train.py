from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pavl.data.dataset import SemiSupervisedNPZDataset, TwoStreamBatchSampler, labeled_unlabeled_indices
from pavl.losses import (
    consistency_loss,
    prototype_alignment,
    semantic_contrastive_loss,
    supervised_loss,
    urm_loss,
)
from pavl.models.pavl import PAVLModel, hashed_text_embeddings
from pavl.utils.ema import update_ema_variables
from pavl.utils.ramp import sigmoid_rampup
from pavl.utils.seed import set_seed


def load_text_embeddings(cfg: dict, device: torch.device) -> torch.Tensor:
    path = cfg.get("text_embeddings")
    dim = int(cfg["model"].get("text_embed_dim", 512))
    class_names = cfg["data"].get("class_names", ["background", "foreground"])
    if path:
        emb = torch.load(path, map_location="cpu")
        if isinstance(emb, dict):
            emb = emb["text_embeddings"]
        return F.normalize(emb.float(), dim=1).to(device)
    return hashed_text_embeddings(class_names, dim=dim, device=device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    set_seed(int(cfg.get("seed", 1337)))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["train"].get("cuda", True) else "cpu")

    train_ds = SemiSupervisedNPZDataset(
        cfg["data"]["manifest"],
        split="train",
        patch_size=tuple(cfg["data"]["patch_size"]),
        training=True,
    )
    labeled_idx, unlabeled_idx = labeled_unlabeled_indices(train_ds)
    sampler = TwoStreamBatchSampler(
        labeled_idx,
        unlabeled_idx,
        batch_size=int(cfg["train"]["batch_size"]),
        labeled_batch_size=int(cfg["train"]["labeled_batch_size"]),
    )
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=int(cfg["train"].get("num_workers", 4)), pin_memory=True)

    student = PAVLModel(**cfg["model"]).to(device)
    teacher = copy.deepcopy(student).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.SGD(
        student.parameters(),
        lr=float(cfg["train"]["lr"]),
        momentum=float(cfg["train"].get("momentum", 0.9)),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    text_embeddings = load_text_embeddings(cfg, device)

    max_iter = int(cfg["train"]["max_iterations"])
    alpha = float(cfg["loss"].get("urm_weight", 0.2))
    beta = float(cfg["loss"].get("clip_weight", 0.3))
    consistency_weight = float(cfg["loss"].get("consistency_weight", 1.0))
    rampup = int(cfg["loss"].get("consistency_rampup", 2000))
    ema_decay = float(cfg["train"].get("ema_decay", 0.99))
    out_dir = Path(cfg["train"].get("output_dir", "checkpoints"))
    out_dir.mkdir(parents=True, exist_ok=True)

    iteration = 0
    pbar = tqdm(total=max_iter, desc="PAVL training")
    while iteration < max_iter:
        for batch in loader:
            if iteration >= max_iter:
                break
            image = batch["image"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            has_label = batch["has_label"].to(device, non_blocking=True)

            student_out = student(image, text_embeddings=text_embeddings)
            with torch.no_grad():
                teacher_out = teacher(image, text_embeddings=None)

            logits = student_out["logits"]
            teacher_probs = torch.softmax(teacher_out["logits"], dim=1)
            student_probs = torch.softmax(logits, dim=1)

            if has_label.any():
                sup = supervised_loss(logits[has_label], label[has_label], cfg["model"]["num_classes"])
            else:
                sup = torch.zeros((), device=device)

            rectified, _ = prototype_alignment(
                student_out["proto_mu"],
                student_out["proto_logvar"],
                teacher_probs,
                lower_q=float(cfg["loss"].get("pa_lower_q", 0.05)),
                upper_q=float(cfg["loss"].get("pa_upper_q", 0.40)),
            )
            con = consistency_loss(
                student_probs,
                teacher_probs,
                rectified_probs=rectified,
                ambiguous_percentile=float(cfg["loss"].get("ambiguous_percentile", 0.70)),
            )
            lur = urm_loss(student_out["urm_logits"], teacher_out["urm_logits"])
            lclip = semantic_contrastive_loss(student_out["clip_logits"], label if has_label.any() else None)
            cw = consistency_weight * sigmoid_rampup(iteration, rampup)
            loss = sup + cw * con + alpha * lur + beta * lclip

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            update_ema_variables(student, teacher, ema_decay, iteration)

            if iteration % int(cfg["train"].get("log_interval", 20)) == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}", sup=f"{sup.item():.4f}", con=f"{con.item():.4f}")
            if iteration > 0 and iteration % int(cfg["train"].get("save_interval", 1000)) == 0:
                torch.save(
                    {"student": student.state_dict(), "teacher": teacher.state_dict(), "config": cfg, "iter": iteration},
                    out_dir / f"pavl_iter_{iteration}.pth",
                )
            iteration += 1
            pbar.update(1)

    torch.save({"student": student.state_dict(), "teacher": teacher.state_dict(), "config": cfg, "iter": iteration}, out_dir / "pavl_final.pth")
    pbar.close()


if __name__ == "__main__":
    main()
