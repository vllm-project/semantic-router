"""Loss functions for the modality-routing trainer."""

import os
import sys
from dataclasses import dataclass

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(_THIS_DIR))  # teacher_kl

from teacher_kl import teacher_kl  # noqa: E402


@dataclass(frozen=True)
class DistillationSettings:
    """How much a student learns from its teacher.

    Attributes:
        temperature: Softmax temperature for the soft-label KL term.
        alpha: Weight of the soft-label term; the hard-label term gets 1 - alpha.
    """

    temperature: float = 3.0
    alpha: float = 0.5


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    hard_loss: torch.Tensor,
    settings: DistillationSettings,
) -> torch.Tensor:
    """Combine a temperature-scaled KL term with the hard-label loss.

    The KL term follows Hinton et al. (2015), including the temperature squared
    factor that keeps its gradient scale comparable to the hard-label term.

    Args:
        student_logits: Student logits of shape [N, C].
        teacher_logits: Teacher logits of shape [N, C], in the same class order.
        hard_loss: Already computed loss of the student against the true labels.
        settings: Temperature and mixing weight.

    Returns:
        alpha * soft_loss + (1 - alpha) * hard_loss.
    """
    # This loss has never rejected non-finite logits, so the shared KL must not either.
    soft_loss = teacher_kl(
        student_logits,
        teacher_logits,
        temperature=settings.temperature,
        normalizer=student_logits.shape[0],
        check_finite=False,
    )
    return settings.alpha * soft_loss + (1 - settings.alpha) * hard_loss
