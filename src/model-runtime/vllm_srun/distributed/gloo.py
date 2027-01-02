"""Checked sums for CPU tensor-parallel workers on a borrowed Gloo group."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from .collectives import CheckedTPGroup
from .topology import Replica


class GlooTPGroup(CheckedTPGroup):
    def __init__(self, replica: Replica, rank: int, group: Any) -> None:
        super().__init__(replica, rank, group, torch.device("cpu"), "Gloo")

    def _agree(self, header: torch.Tensor) -> bool:
        reports = [torch.empty_like(header) for _ in range(self.size)]
        dist.all_gather(reports, header, group=self._group)
        return all(torch.equal(header, report) for report in reports)
