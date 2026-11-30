"""
The InfiniBand NIC each rank sends its in-memory copies through, host to host.

UCX picks NICs on its own and does not know which GPU a rank drives: all ranks of a node then share a few NICs
(measured on this cluster: 5 GB/s per rank instead of 11-19 GB/s with one NIC per rank). The NIC closest to a GPU (its
"rail") is the one NCCL uses for that GPU, and a copy sent there takes NCCL's bandwidth: measured, a 4 GiB send per
rank cut a concurrent all-reduce from 409 to 122 GB/s, and the step after a copy took 0.75 s longer (375B setup,
16 nodes). A node can have InfiniBand NICs that are no GPU's rail (here mlx5_1 and mlx5_6, one per CPU socket):
each rank sends through the closest of those on its GPU's NUMA node (all-reduce unchanged, 409 GB/s, with 4 ranks
per NIC at 74 GB/s per node), and through its rail only on a node without one. All of it from the PCI topology in
sysfs.
"""

import fcntl
import logging
import os
import re
import socket
import struct
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger()

SIOCGIFADDR = 0x8915


def pci_path(sysfs: Path, bdf: str) -> List[str]:
    """The device's path in the PCI tree, root complex first."""
    return (sysfs / "bus/pci/devices" / bdf).resolve().parts


def active_nics(sysfs: Path) -> Dict[str, List[str]]:
    """InfiniBand devices with an active port 1 -> their PCI path."""
    out = {}
    for dev in sorted((sysfs / "class/infiniband").glob("*")):
        port = dev / "ports/1"
        try:
            active = "ACTIVE" in (port / "state").read_text()
            if not active or (port / "link_layer").read_text().strip() != "InfiniBand":
                continue
        except OSError:
            continue
        out[dev.name] = (dev / "device").resolve().parts
    return out


def natural(name: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def numa_node(device: Path) -> int:
    try:
        return int((device / "numa_node").read_text())
    except (OSError, ValueError):
        return -1


def nvidia_gpus(sysfs: Path) -> List[str]:
    """PCI addresses of the node's NVIDIA GPUs (all of them, whatever CUDA_VISIBLE_DEVICES shows this process)."""
    out = []
    for dev in sorted((sysfs / "bus/pci/devices").glob("*")):
        try:
            if (dev / "vendor").read_text().strip() == "0x10de" and (dev / "class").read_text().startswith("0x0302"):
                out.append(dev.name)
        except OSError:
            continue
    return out


def closest_nic(gpu_bdf: str, sysfs: Path = Path("/sys"), nics: Optional[Dict[str, List[str]]] = None) -> Optional[str]:
    """The active InfiniBand NIC (of nics, default all) with the fewest PCI hops to the GPU; ties go to the lowest
    index, as in NCCL."""
    gpu = pci_path(sysfs, gpu_bdf)
    best = None
    for name, nic in (active_nics(sysfs) if nics is None else nics).items():
        common = 0
        while common < min(len(gpu), len(nic)) and gpu[common] == nic[common]:
            common += 1
        hops = len(gpu) + len(nic) - 2 * common
        if best is None or (hops, natural(name)) < (best[0], natural(best[1])):
            best = (hops, name)
    return None if best is None else best[1]


def copy_nic(gpu_bdf: str, sysfs: Path = Path("/sys")) -> Optional[str]:
    """The NIC for this GPU's copies: the closest active InfiniBand NIC on its NUMA node that is no GPU's rail, else
    its rail."""
    nics = active_nics(sysfs)
    rails = {closest_nic(g, sysfs, nics) for g in nvidia_gpus(sysfs)}
    numa = numa_node(sysfs / "bus/pci/devices" / gpu_bdf)
    spare = {name: path for name, path in nics.items() if name not in rails and numa_node(Path(*path)) == numa}
    return closest_nic(gpu_bdf, sysfs, spare) or closest_nic(gpu_bdf, sysfs, nics)


def gpu_bdf(device: int) -> str:
    import torch

    p = torch.cuda.get_device_properties(device)
    return f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"


def rail_nic(local_rank: int, override: str = "") -> Optional[str]:
    """The NIC of this local rank's copies: the ft.ucx_net_devices entry if given (one per local rank), else from
    sysfs (copy_nic)."""
    if override:
        nics = override.split(",")
        return nics[local_rank % len(nics)].split(":")[0]
    try:
        return copy_nic(gpu_bdf(local_rank))
    except Exception as e:  # no sysfs, no CUDA properties: UCX then picks the NICs itself
        logger.warning(f"ft: could not find the NIC closest to GPU {local_rank}: {e!r}")
        return None


def is_rail(local_rank: int, nic: Optional[str]) -> bool:
    """Whether the NIC is the one NCCL uses for this local rank's GPU (or unknown): a send there competes with NCCL."""
    try:
        return nic is None or nic == closest_nic(gpu_bdf(local_rank))
    except Exception:
        return True


def pin_ucx_rail(local_rank: int, override: str = ""):
    """Points UCX at this rank's rail. Call before UCX initializes (before the first process group)."""
    if "UCX_NET_DEVICES" in os.environ and not override:
        logger.info(f"ft: UCX_NET_DEVICES={os.environ['UCX_NET_DEVICES']} is already set, kept")
        return
    nic = rail_nic(local_rank, override)
    if nic is not None:
        os.environ["UCX_NET_DEVICES"] = f"{nic}:1"
        logger.info(f"ft: in-memory copies of local rank {local_rank} go through {nic}")


def ipv4(ifname: str) -> Optional[str]:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            addr = fcntl.ioctl(s.fileno(), SIOCGIFADDR, struct.pack("256s", ifname[:15].encode()))
        except OSError:
            return None
    return socket.inet_ntoa(addr[20:24])


def rail_netdev(nic: Optional[str], sysfs: Path = Path("/sys")) -> Optional[str]:
    """The IPoIB interface of the NIC, if it has an IPv4 address (for gloo)."""
    if nic is None:
        return None
    net = sysfs / "class/infiniband" / nic / "device/net"
    names = sorted(p.name for p in net.glob("*")) if net.is_dir() else []
    return next((n for n in names if ipv4(n) is not None), None)
