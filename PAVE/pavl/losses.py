from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    valid = target >= 0
    target = target.clamp_min(0)
    one_hot = F.one_hot(target, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()
    valid = valid[:, None].float()
    probs = probs * valid
    one_hot = one_hot * valid
    dims = (0, 2, 3, 4)
    inter = torch.sum(probs * one_hot, dims)
    denom = torch.sum(probs + one_hot, dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def supervised_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
    ce = F.cross_entropy(logits, target.clamp_min(0), ignore_index=-1)
    return ce + dice_loss(logits, target, num_classes)


def urm_loss(student_urm_logits: torch.Tensor, teacher_urm_logits: torch.Tensor) -> torch.Tensor:
    s = student_urm_logits.permute(0, 2, 3, 4, 1).reshape(-1, student_urm_logits.shape[1])
    t = teacher_urm_logits.permute(0, 2, 3, 4, 1).reshape(-1, teacher_urm_logits.shape[1])
    return 1.0 - F.cosine_similarity(s, t.detach(), dim=1).mean()


def entropy_from_probs(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return -(probs * torch.log(probs.clamp_min(eps))).sum(dim=1)


def prototype_alignment(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    teacher_probs: torch.Tensor,
    lower_q: float = 0.05,
    upper_q: float = 0.40,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build uncertainty-aware prototypes and rectified pseudo-labels.

    Args:
        mu/logvar: projected Gaussian parameters [B,E,D,H,W].
        teacher_probs: teacher pseudo-label distribution [B,C,D,H,W].

    Returns:
        rectified_probs: class probabilities from negative W2 distance.
        distances: W2 distance maps [B,C,D,H,W].
    """

    b, embed_dim = mu.shape[:2]
    num_classes = teacher_probs.shape[1]
    var = torch.exp(logvar)
    scalar_uncertainty = var.mean(dim=1)
    pseudo = teacher_probs.argmax(dim=1)
    mu_flat = mu.permute(0, 2, 3, 4, 1).reshape(-1, embed_dim)
    sigma_flat = torch.sqrt(var).permute(0, 2, 3, 4, 1).reshape(-1, embed_dim)
    unc_flat = scalar_uncertainty.reshape(-1)
    pseudo_flat = pseudo.reshape(-1)

    prototypes_mu = []
    prototypes_sigma = []
    for cls in range(num_classes):
        cls_mask = pseudo_flat == cls
        if cls_mask.sum() == 0:
            prototypes_mu.append(mu_flat.mean(dim=0))
            prototypes_sigma.append(sigma_flat.mean(dim=0))
            continue
        cls_unc = unc_flat[cls_mask]
        lo = torch.quantile(cls_unc, lower_q)
        hi = torch.quantile(cls_unc, upper_q)
        reliable = cls_mask & (unc_flat >= lo) & (unc_flat <= hi)
        if reliable.sum() == 0:
            reliable = cls_mask
        weights = 1.0 / unc_flat[reliable].clamp_min(eps)
        weights = weights / weights.sum().clamp_min(eps)
        prototypes_mu.append(torch.sum(mu_flat[reliable] * weights[:, None], dim=0))
        prototypes_sigma.append(torch.sum(sigma_flat[reliable] * weights[:, None], dim=0))

    proto_mu = torch.stack(prototypes_mu, dim=0)
    proto_sigma = torch.stack(prototypes_sigma, dim=0)
    mu_vox = mu_flat[:, None, :]
    sigma_vox = sigma_flat[:, None, :]
    distances = ((mu_vox - proto_mu[None]) ** 2).sum(dim=-1) + ((sigma_vox - proto_sigma[None]) ** 2).sum(dim=-1)
    distances = distances.reshape(b, *mu.shape[-3:], num_classes).permute(0, 4, 1, 2, 3)
    rectified_probs = torch.softmax(-distances, dim=1)
    return rectified_probs, distances


def consistency_loss(
    student_probs: torch.Tensor,
    teacher_probs: torch.Tensor,
    rectified_probs: torch.Tensor | None = None,
    ambiguous_percentile: float = 0.70,
    eps: float = 1e-6,
) -> torch.Tensor:
    target = rectified_probs.detach() if rectified_probs is not None else teacher_probs.detach()
    entropy = entropy_from_probs(teacher_probs.detach())
    threshold = torch.quantile(entropy.reshape(entropy.shape[0], -1), ambiguous_percentile, dim=1)
    mask = entropy >= threshold[:, None, None, None]
    sq = (student_probs - target).pow(2).sum(dim=1)
    return (sq * mask.float()).sum() / (mask.float().sum() + eps)


def semantic_contrastive_loss(clip_logits: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
    """Contrast global visual-text logits against image-level classes.

    For binary segmentation, a labeled image is foreground if any foreground
    voxel exists. For unlabeled images, use the strongest CLIP logit as pseudo
    target by default.
    """

    target = clip_logits.detach().argmax(dim=1)
    if labels is not None:
        flat = labels.reshape(labels.shape[0], -1)
        valid = flat.max(dim=1).values >= 0
        if valid.any():
            foreground = flat[valid].max(dim=1).values.clamp_min(0)
            target[valid] = foreground.clamp_max(clip_logits.shape[1] - 1).long()
    return F.cross_entropy(clip_logits, target)
