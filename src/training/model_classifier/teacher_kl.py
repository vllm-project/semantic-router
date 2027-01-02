"""Temperature-scaled teacher KL shared by the classifier training workflows."""

import math

import torch
from torch.nn import functional

_LOGIT_RANK = 2
_MINIMUM_LABELS = 2


def teacher_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float,
    normalizer: int,
    eligible: torch.Tensor | None = None,
    check_finite: bool = True,
) -> torch.Tensor:
    """Return T² · KL(teacher || student), summed over rows and divided by a count.

    The temperature-squared factor follows Hinton et al. (2015) and keeps the
    gradient scale comparable to a hard-label term. The teacher is detached, so
    only the student receives gradients. The computation runs in float32.

    The caller owns everything around this term: how it is mixed with a
    hard-label loss, which rows are eligible, and what the normalizer means.

    Args:
        student_logits: Student logits of shape [N, C].
        teacher_logits: Teacher logits of shape [N, C], in the same class order.
        temperature: Softmax temperature; finite and positive.
        normalizer: Logical example count the summed KL is divided by. It must be a
            positive integer and at least N, so a microbatch can be scaled by the
            size of the logical batch it belongs to.
        eligible: Optional boolean mask of shape [N]. Only True rows contribute,
            and the other rows of both logit tensors are never read.
        check_finite: Reject non-finite student logits, non-finite teacher logits
            on eligible rows, and a non-finite loss.

    Returns:
        A scalar tensor. When no row is eligible it is a zero that stays connected
        to the student's graph.

    Raises:
        ValueError: If an argument or a tensor shape, dtype or device is invalid,
            or a finite check fails.
    """
    if type(normalizer) is not int or normalizer <= 0:
        raise ValueError("Teacher KL normalizer must be a positive integer")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Teacher KL temperature must be finite and positive")
    if (
        student_logits.ndim != _LOGIT_RANK
        or student_logits.shape[1] < _MINIMUM_LABELS
        or student_logits.shape[0] > normalizer
        or teacher_logits.shape != student_logits.shape
        or not student_logits.is_floating_point()
        or not teacher_logits.is_floating_point()
        or teacher_logits.device != student_logits.device
        or (
            eligible is not None
            and (
                eligible.shape != student_logits.shape[:1]
                or eligible.dtype != torch.bool
                or eligible.device != student_logits.device
            )
        )
        or (check_finite and not torch.isfinite(student_logits).all())
    ):
        raise ValueError(
            "Teacher KL logits and mask must have compatible "
            + ("finite " if check_finite else "")
            + "geometry"
        )
    if eligible is not None and not eligible.any():
        # Connected zero without summing possibly huge finite masked logits.
        return student_logits.float()[:0].sum()
    student = student_logits if eligible is None else student_logits[eligible]
    teacher = teacher_logits.detach()
    teacher = teacher if eligible is None else teacher[eligible]
    student = student.float() / temperature
    teacher = teacher.float() / temperature
    if check_finite and not torch.isfinite(teacher).all():
        raise ValueError("Eligible teacher logits must be finite")
    student_logp = functional.log_softmax(student, dim=-1)
    teacher_logp = functional.log_softmax(teacher, dim=-1)
    loss = functional.kl_div(
        student_logp, teacher_logp, log_target=True, reduction="sum"
    ) * (temperature**2 / normalizer)
    if check_finite and not torch.isfinite(loss):
        raise ValueError("Teacher KL loss must be finite")
    return loss
