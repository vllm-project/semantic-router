"""The shared teacher KL gives both callers the loss they gave before it existed.

``REFERENCE_*`` are frozen copies of the two formulas as they stood before they
were extracted. ``GOLDEN_*`` are the values those original implementations
returned for the fixed logits below, captured at the commit before the refactor.
The retention values were bit-identical afterwards; the modality values moved by
at most one float32 rounding step, which the tolerance allows.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # Torch is optional for the rest of this test tree.
    torch = None
else:
    from src.training.model_classifier.sequence_repair.retention import (
        masked_teacher_kl,
    )
    from src.training.model_classifier.teacher_kl import teacher_kl

MODALITY_LOSSES = (
    Path(__file__).resolve().parents[1]
    / "model_classifier"
    / "modality_routing_classifier"
    / "modality_losses.py"
)

# float32 sums of a handful of rows differ from the old formulas by about 1e-7.
RTOL, ATOL = 1e-6, 1e-7

NAN = float("nan")
STUDENT = [
    [1.2, -0.7, 0.3, 2.1],
    [0.4, 0.1, -1.5, 0.9],
    [-0.8, 1.9, 0.2, -0.3],
    [2.5, -1.1, 0.6, 0.0],
    [9.0, -9.0, 4.0, -4.0],
    [-0.2, 0.8, 1.4, -1.0],
]
TEACHER = [
    [0.9, -0.2, 0.5, 1.7],
    [0.1, 0.6, -0.9, 1.2],
    [-0.5, 1.4, 0.0, -0.1],
    [1.8, -0.4, 0.9, 0.3],
    [0.7, -0.3, 0.2, -0.1],
    [0.3, 0.2, 1.1, -0.6],
]
# Rows 1 and 4 are masked out. Row 4's teacher logits are NaN and must never be read.
MASK = [True, False, True, True, False, True]
HARD_LOSS = 0.4
ROWS = len(STUDENT)

# Retention caller with a logical batch of ROWS examples, by temperature.
GOLDEN_RETENTION = {
    0.5: 0.0191068575,
    2.0: 0.060093753,
    2.5: 0.0612615272,
    3.0: 0.0617076978,
}
# Modality caller with a hard loss of HARD_LOSS, by (temperature, alpha).
GOLDEN_MODALITY = {
    (0.5, 0.5): 0.357345849,
    (0.5, 0.3): 0.37440753,
    (2.0, 0.5): 1.08847642,
    (2.0, 0.3): 0.813085914,
    (2.5, 0.5): 1.24699092,
    (2.5, 0.3): 0.908194542,
    (3.0, 0.5): 1.37561762,
    (3.0, 0.3): 0.985370517,
}


def reference_distillation_loss(student, teacher, hard_loss, temperature, alpha):
    """modality_losses.distillation_loss before the extraction."""
    functional = torch.nn.functional
    soft_loss = functional.kl_div(
        functional.log_softmax(student / temperature, dim=-1),
        functional.softmax(teacher / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature**2)
    return alpha * soft_loss + (1 - alpha) * hard_loss


def reference_masked_teacher_kl(
    logits, teacher_logits, eligible, examples_per_step, temperature
):
    """retention.masked_teacher_kl before the extraction, without its validation."""
    functional = torch.nn.functional
    student = logits[eligible].float() / temperature
    teacher = teacher_logits.detach()[eligible].float() / temperature
    return functional.kl_div(
        functional.log_softmax(student, dim=-1),
        functional.log_softmax(teacher, dim=-1),
        log_target=True,
        reduction="sum",
    ) * (temperature**2 / examples_per_step)


def load_modality_losses():
    """Import the flat modality module the way its trainer does."""
    saved_path = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location(
            "modality_losses_under_test", MODALITY_LOSSES
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
    return module


@unittest.skipIf(torch is None, "Optional mathematical tests need Torch")
class TeacherKlEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modality = load_modality_losses()

    def setUp(self):
        self.student = torch.tensor(STUDENT, requires_grad=True)
        self.teacher = torch.tensor(TEACHER)
        self.teacher_with_nan = self.teacher.clone()
        self.teacher_with_nan[4] = NAN
        self.mask = torch.tensor(MASK)

    def close(self, actual, expected):
        torch.testing.assert_close(
            actual, torch.as_tensor(expected, dtype=actual.dtype), rtol=RTOL, atol=ATOL
        )

    def test_retention_caller_matches_the_original(self):
        for temperature, golden in GOLDEN_RETENTION.items():
            for steps in (ROWS, 2 * ROWS):  # a microbatch of a larger logical batch
                with self.subTest(temperature=temperature, steps=steps):
                    actual = masked_teacher_kl(
                        self.student,
                        self.teacher_with_nan,
                        self.mask,
                        examples_per_step=steps,
                        temperature=temperature,
                    )
                    self.close(actual, golden * ROWS / steps)
                    self.close(
                        actual,
                        reference_masked_teacher_kl(
                            self.student,
                            self.teacher_with_nan,
                            self.mask,
                            steps,
                            temperature,
                        ),
                    )

    def test_modality_caller_matches_the_original(self):
        for (temperature, alpha), golden in GOLDEN_MODALITY.items():
            with self.subTest(temperature=temperature, alpha=alpha):
                actual = self.modality.distillation_loss(
                    self.student,
                    self.teacher,
                    torch.tensor(HARD_LOSS),
                    self.modality.DistillationSettings(temperature, alpha),
                )
                self.close(actual, golden)
                self.close(
                    actual,
                    reference_distillation_loss(
                        self.student,
                        self.teacher,
                        torch.tensor(HARD_LOSS),
                        temperature,
                        alpha,
                    ),
                )

    def test_gradients_match_the_original(self):
        temperature = 2.5
        for name, call, reference in (
            (
                "retention",
                lambda s: masked_teacher_kl(
                    s,
                    self.teacher_with_nan,
                    self.mask,
                    examples_per_step=ROWS,
                    temperature=temperature,
                ),
                lambda s: reference_masked_teacher_kl(
                    s, self.teacher_with_nan, self.mask, ROWS, temperature
                ),
            ),
            (
                "modality",
                lambda s: self.modality.distillation_loss(
                    s,
                    self.teacher,
                    torch.tensor(HARD_LOSS),
                    self.modality.DistillationSettings(temperature, 0.5),
                ),
                lambda s: reference_distillation_loss(
                    s, self.teacher, torch.tensor(HARD_LOSS), temperature, 0.5
                ),
            ),
        ):
            with self.subTest(caller=name):
                new = self.student.detach().clone().requires_grad_()
                old = self.student.detach().clone().requires_grad_()
                call(new).backward()
                reference(old).backward()
                torch.testing.assert_close(new.grad, old.grad, rtol=1e-5, atol=1e-7)

    def test_masked_rows_are_never_read(self):
        baseline = masked_teacher_kl(
            self.student, self.teacher_with_nan, self.mask, examples_per_step=ROWS
        )
        changed_student = self.student.detach().clone()
        changed_teacher = self.teacher_with_nan.clone()
        for row in (1, 4):  # the masked rows, one with finite and one with NaN logits
            changed_student[row] = torch.tensor([3.0, -2.0, 7.0, 0.5])
            changed_teacher[row] = torch.tensor([-6.0, 1.0, 2.0, 9.0])
        changed = masked_teacher_kl(
            changed_student, changed_teacher, self.mask, examples_per_step=ROWS
        )
        self.close(changed, baseline)

    def test_teacher_receives_no_gradient(self):
        teacher = self.teacher_with_nan.clone().requires_grad_()
        loss = teacher_kl(
            self.student,
            teacher,
            temperature=2.5,
            normalizer=ROWS,
            eligible=self.mask,
        )
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.isfinite(self.student.grad).all())
        self.assertEqual(self.student.grad[1].abs().sum().item(), 0.0)  # masked row
        self.assertEqual(self.student.grad[4].abs().sum().item(), 0.0)  # masked row

    def test_no_eligible_row_is_a_connected_zero(self):
        loss = teacher_kl(
            self.student,
            self.teacher_with_nan,
            temperature=2.5,
            normalizer=ROWS,
            eligible=torch.zeros(ROWS, dtype=torch.bool),
        )
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertEqual(self.student.grad.abs().sum().item(), 0.0)

    def test_mask_of_every_row_equals_no_mask(self):
        every = torch.ones(ROWS, dtype=torch.bool)
        kwargs = {"temperature": 2.5, "normalizer": ROWS}
        self.close(
            teacher_kl(self.student, self.teacher, eligible=every, **kwargs),
            teacher_kl(self.student, self.teacher, **kwargs),
        )

    def test_modality_loss_still_does_not_reject_non_finite_logits(self):
        student = self.student.detach().clone()
        student[0, 0] = NAN
        settings = self.modality.DistillationSettings(2.5, 0.5)
        loss = self.modality.distillation_loss(
            student, self.teacher, torch.tensor(HARD_LOSS), settings
        )
        self.assertTrue(torch.isnan(loss))
        with self.assertRaises(ValueError):
            teacher_kl(student, self.teacher, temperature=2.5, normalizer=ROWS)

    def test_invalid_arguments_raise(self):
        base = {"temperature": 2.0, "normalizer": ROWS, "eligible": self.mask}
        invalid = (
            {"normalizer": 0},
            {"normalizer": True},
            {"normalizer": 2.0},
            {"normalizer": ROWS - 1},  # fewer than the rows it divides
            {"temperature": 0},
            {"temperature": True},
            {"temperature": float("inf")},
            {"eligible": self.mask.int()},
            {"eligible": self.mask[:-1]},
        )
        for override in invalid:
            with self.subTest(override=override), self.assertRaises(ValueError):
                teacher_kl(self.student, self.teacher, **{**base, **override})
        for student, teacher in (
            (self.student[:, :1], self.teacher[:, :1]),  # a single class
            (self.student, self.teacher[:, :3]),  # class counts differ
            (self.student.detach().long(), self.teacher),  # not floating point
        ):
            with self.subTest(student=student.shape), self.assertRaises(ValueError):
                teacher_kl(student, teacher, **base)

    def test_non_finite_values_are_rejected_when_checked(self):
        base = {"temperature": 2.0, "normalizer": ROWS, "eligible": self.mask}
        student = self.student.detach().clone()
        student[1, 1] = float("inf")  # even on a masked row
        with self.assertRaises(ValueError):
            teacher_kl(student, self.teacher, **base)
        teacher = self.teacher.clone()
        teacher[0, 0] = NAN  # on an eligible row
        with self.assertRaises(ValueError):
            teacher_kl(self.student, teacher, **base)


if __name__ == "__main__":
    unittest.main()
