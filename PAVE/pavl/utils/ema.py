import torch


@torch.no_grad()
def update_ema_variables(student: torch.nn.Module, teacher: torch.nn.Module, alpha: float, step: int) -> None:
    """Mean-teacher EMA update with common warm-up correction."""
    alpha = min(1.0 - 1.0 / (step + 1.0), alpha)
    for ema_param, param in zip(teacher.parameters(), student.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1.0 - alpha)
