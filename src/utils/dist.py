from __future__ import annotations
from dataclasses import dataclass
import os
from typing import Optional

import torch


@dataclass
class DistInfo:
    is_distributed: bool
    rank: int
    world_size: int
    local_rank: int


def init_distributed() -> DistInfo:
    """Initialize torch.distributed if env vars indicate a torchrun launch."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl", init_method="env://")

        torch.cuda.set_device(local_rank)
        return DistInfo(True, rank, world_size, local_rank)

    return DistInfo(False, 0, 1, 0)


def is_main_process() -> bool:
    return (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0


def barrier() -> None:
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
