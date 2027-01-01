"""``fast.Masks`` keeps no masks between forwards, however many lengths it has built."""

import gc

import torch
from vllm_srun.engines.native import fast


def _tensor_bytes():
    gc.collect()
    return sum(
        value.nbytes for value in gc.get_objects() if type(value) is torch.Tensor
    )


def test_masks_of_many_lengths_leave_no_memory_behind():
    masks = fast.Masks()
    before = _tensor_bytes()
    for length in range(8, 520, 8):
        attention_mask = torch.ones(1, length, dtype=torch.long)
        attention_mask[0, -1] = 0
        built = masks.build(attention_mask, padded=True)
        assert built["full"].shape == (1, 1, length, length)
    del attention_mask, built
    # Keeping one [T, T] mask per length would hold 5.7 MB.
    assert _tensor_bytes() - before < 1 << 20
