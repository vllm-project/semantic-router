"""Check weighted Matryoshka losses on small CPU tensors."""

from __future__ import annotations

import math
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None
else:
    from src.training.model_embeddings.multimodal.small.losses.matryoshka import (
        MatryoshkaLoss,
        TwoDMSELoss,
    )

    class _TinyExitModel(torch.nn.Module):
        def forward(self, *, target_layer=None, target_dim=None):
            if target_layer == 1:
                embeddings = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
            else:
                embeddings = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
            return torch.nn.functional.normalize(embeddings[:, :target_dim], dim=-1)


@unittest.skipIf(torch is None, "requires PyTorch")
class MatryoshkaLossTest(unittest.TestCase):
    def test_weighted_dimensions_keep_their_input_pairs(self):
        embeddings = torch.ones(1, 2)
        for dimensions, weights in (([2, 1], [3.0, 1.0]), ([1, 2], [1.0, 3.0])):
            with self.subTest(dimensions=dimensions):
                loss = MatryoshkaLoss(
                    dim_schedule=dimensions,
                    base_loss_fn=lambda anchor, _: anchor.new_tensor(anchor.shape[-1]),
                    dim_weights=weights,
                )
                self.assertAlmostEqual(loss(embeddings, embeddings).item(), 1.75)

    def test_2d_weights_follow_dimensions(self):
        loss = TwoDMSELoss(
            layer_schedule=[2],
            dim_schedule=[2, 1],
            temperature=1.0,
            kl_weight=0.0,
            dim_weights=[3.0, 1.0],
        )
        self._assert_weighted_exit_loss(loss)

    def test_2d_weights_follow_layers(self):
        loss = TwoDMSELoss(
            layer_schedule=[2, 1],
            dim_schedule=[2],
            temperature=1.0,
            kl_weight=0.0,
            layer_weights=[3.0, 1.0],
        )
        self._assert_weighted_exit_loss(loss)

    def test_rejects_weights_that_do_not_match_schedule_length(self):
        with self.assertRaisesRegex(ValueError, "dim_weights"):
            MatryoshkaLoss(dim_schedule=[2, 1], dim_weights=[1.0])
        with self.assertRaisesRegex(ValueError, "dim_weights"):
            TwoDMSELoss(layer_schedule=[1], dim_schedule=[2, 1], dim_weights=[1.0])
        with self.assertRaisesRegex(ValueError, "layer_weights"):
            TwoDMSELoss(
                layer_schedule=[2, 1], dim_schedule=[1], layer_weights=[1.0, 2.0, 3.0]
            )

    def _assert_weighted_exit_loss(self, loss: TwoDMSELoss):
        # The smaller exit yields identical vectors, and the larger exit yields
        # orthogonal vectors. Their contrastive losses at temperature 1 follow.
        smaller_loss = math.log(2)
        larger_loss = math.log1p(math.exp(-1))
        expected = (smaller_loss + 3 * larger_loss) / 4
        actual = loss(_TinyExitModel(), {}, {})["loss"].item()
        self.assertAlmostEqual(actual, expected, places=6)
