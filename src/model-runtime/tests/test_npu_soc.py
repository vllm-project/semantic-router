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
    ],
)
def test_recorded_names_resolve_to_their_soc_version(name, soc):
    assert npu_soc.of(name) == soc


@pytest.mark.parametrize(
    "name",
    [None, "", "Ascend910", "Ascend910B2", "Ascend910_9362", "AscendNPU"],
)
def test_unrecorded_names_resolve_to_none(name):
    """An unrecorded variant keeps the reference; the family prefix decides nothing.

    ``Ascend910_9362`` is Ascend 910B3-class silicon CANN compiles as
    ``ascend910_93``; trimming it at ``_`` (``soc_name``, the label helper)
    would claim ``Ascend910`` and with it every other 910 variant.
    """
    assert npu_soc.of(name) is None
