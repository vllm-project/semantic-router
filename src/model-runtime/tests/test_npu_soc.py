"""The device-name table the NPU kernel gates key on."""

from __future__ import annotations

import pytest
from vllm_srun.accel import npu_soc


@pytest.mark.parametrize(
    ("name", "soc"),
    [
        ("Ascend950DT", "ascend950dt"),
        ("Ascend950DT_9572", "ascend950dt"),
        ("Ascend910B1", "ascend910b"),
        ("Ascend910B2", "ascend910b"),
        ("Ascend910_9362", "ascend910_93"),
    ],
)
def test_recorded_names_resolve_to_their_soc_version(name, soc):
    assert npu_soc.of(name) == soc


@pytest.mark.parametrize(
    "name",
    [None, "", "Ascend910", "Ascend910B4", "Ascend910_9999", "AscendNPU"],
)
def test_unrecorded_names_resolve_to_none(name):
    """An unrecorded variant keeps the reference; the family prefix decides nothing.

    ``Ascend910B4`` shares the ``Ascend910B`` family prefix with the measured
    ``Ascend910B1`` and ``Ascend910B2``; ``Ascend910_9999`` shares the 910B3-class
    shape without a record. Neither may inherit a measured soc_version.
    """
    assert npu_soc.of(name) is None
