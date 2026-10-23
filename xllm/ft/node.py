"""
Resources of the local node, discovered at run time so that no cluster constant
is needed: GPU count, size and free space of the RAM-backed filesystem holding
the in-memory copies, the space our own slot files already take there, and
physical and available RAM.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class NodeResources:
    gpus: int
    shm_bytes: int  # size of the filesystem holding the slot directory
    shm_free_bytes: int  # space free in it: other jobs' files may already take a large part
    ram_bytes: int
    ram_available_bytes: int  # MemAvailable: tmpfs files, ours or not, are not available
    slot_dir_bytes: int  # space the files already in the slot directory take (the slots of a run before a restart)


def gpus_per_node() -> int:
    """The launcher's ranks per node (the ft agent and torchrun set LOCAL_WORLD_SIZE), else the visible GPUs."""
    return int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))


def existing_ancestor(path: Path) -> Path:
    path = path.absolute()
    while not path.exists():
        path = path.parent
    return path


def used_bytes(path: Path) -> int:
    """Space the files under path take (allocated blocks, not their apparent size); 0 if it does not exist."""
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_blocks * 512
            except FileNotFoundError:  # removed while we walk
                pass
    return total


def available_ram() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")


def discover_node(slot_dir: str) -> NodeResources:
    st = os.statvfs(existing_ancestor(Path(slot_dir)))
    return NodeResources(
        gpus=gpus_per_node(),
        shm_bytes=st.f_frsize * st.f_blocks,
        shm_free_bytes=st.f_frsize * st.f_bavail,
        ram_bytes=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        ram_available_bytes=available_ram(),
        slot_dir_bytes=used_bytes(Path(slot_dir)),
    )
