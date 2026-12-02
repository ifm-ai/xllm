from pathlib import Path

from xllm.ft.rail import closest_nic, copy_nic, is_rail, pin_ucx_rail, rail_nic

# PCI paths of an HGX H100 node of this cluster (GPU bus -> path, NIC -> path); mlx5_1 and mlx5_6 share a switch
# with GPUs 0 and 4 but are on another network
GPUS = {
    "19": "pci0000:15/0000:15:01.0/0000:16:00.0/0000:17:01.0",
    "3b": "pci0000:37/0000:37:01.0/0000:38:00.0/0000:39:01.0",
    "4c": "pci0000:48/0000:48:01.0/0000:49:00.0/0000:4a:01.0",
    "5d": "pci0000:59/0000:59:01.0/0000:5a:00.0/0000:5b:01.0",
    "9b": "pci0000:97/0000:97:01.0/0000:98:00.0/0000:99:01.0",
    "bb": "pci0000:b7/0000:b7:01.0/0000:b8:00.0/0000:b9:01.0",
    "cb": "pci0000:c7/0000:c7:01.0/0000:c8:00.0/0000:c9:01.0",
    "db": "pci0000:d7/0000:d7:01.0/0000:d8:00.0/0000:d9:01.0",
}
NICS = {
    "mlx5_0": "pci0000:15/0000:15:01.0/0000:16:00.0/0000:17:02.0/0000:1a:00.0",
    "mlx5_1": "pci0000:15/0000:15:01.0/0000:16:00.0/0000:17:03.0/0000:1b:00.0",
    "mlx5_2": "pci0000:37/0000:37:01.0/0000:38:00.0/0000:39:02.0/0000:3c:00.0",
    "mlx5_3": "pci0000:48/0000:48:01.0/0000:49:00.0/0000:4a:02.0/0000:4d:00.0",
    "mlx5_4": "pci0000:59/0000:59:01.0/0000:5a:00.0/0000:5b:02.0/0000:5e:00.0",
    "mlx5_5": "pci0000:97/0000:97:01.0/0000:98:00.0/0000:99:02.0/0000:9c:00.0",
    "mlx5_6": "pci0000:97/0000:97:01.0/0000:98:00.0/0000:99:03.0/0000:9d:00.0",
    "mlx5_7": "pci0000:b7/0000:b7:01.0/0000:b8:00.0/0000:b9:02.0/0000:bc:00.0",
    "mlx5_8": "pci0000:c7/0000:c7:01.0/0000:c8:00.0/0000:c9:02.0/0000:cc:00.0",
    "mlx5_9": "pci0000:d7/0000:d7:01.0/0000:d8:00.0/0000:d9:02.0/0000:dc:00.0",
}
NCCL_CHOICE = ["mlx5_0", "mlx5_2", "mlx5_3", "mlx5_4", "mlx5_5", "mlx5_7", "mlx5_8", "mlx5_9"]


def socket_of(path: str) -> str:
    return "0" if path.split("/")[0] < "pci0000:80" else "1"


def fake_sysfs(root: Path, down=(), nics=None) -> Path:
    for bus, parent in GPUS.items():
        dev = root / "devices" / parent / f"0000:{bus}:00.0"
        dev.mkdir(parents=True)
        (dev / "vendor").write_text("0x10de\n")
        (dev / "class").write_text("0x030200\n")
        (dev / "numa_node").write_text(socket_of(parent) + "\n")
        (root / "bus/pci/devices").mkdir(parents=True, exist_ok=True)
        (root / "bus/pci/devices" / f"0000:{bus}:00.0").symlink_to(dev)
    for name, path in (NICS if nics is None else nics).items():
        dev = root / "devices" / path
        dev.mkdir(parents=True)
        (dev / "numa_node").write_text(socket_of(path) + "\n")
        port = root / "class/infiniband" / name / "ports/1"
        port.mkdir(parents=True)
        (port / "state").write_text("1: DOWN\n" if name in down else "4: ACTIVE\n")
        (port / "link_layer").write_text("InfiniBand\n")
        (root / "class/infiniband" / name / "device").symlink_to(dev)
    return root


def test_each_gpu_gets_the_nic_nccl_picks(tmp_path):
    sysfs = fake_sysfs(tmp_path)
    assert [closest_nic(f"0000:{bus}:00.0", sysfs) for bus in GPUS] == NCCL_CHOICE


def test_copies_go_through_the_nics_no_gpu_uses_on_the_gpus_socket(tmp_path):
    sysfs = fake_sysfs(tmp_path)
    assert [copy_nic(f"0000:{bus}:00.0", sysfs) for bus in GPUS] == ["mlx5_1"] * 4 + ["mlx5_6"] * 4


def test_copies_go_through_the_rail_without_a_spare_nic(tmp_path):
    sysfs = fake_sysfs(tmp_path, nics={n: p for n, p in NICS.items() if n not in ("mlx5_1", "mlx5_6")})
    assert [copy_nic(f"0000:{bus}:00.0", sysfs) for bus in GPUS] == NCCL_CHOICE


def test_copies_stay_on_the_gpus_socket(tmp_path):
    sysfs = fake_sysfs(tmp_path, down={"mlx5_6"})  # socket 1 has no spare NIC: its GPUs keep their rails
    assert [copy_nic(f"0000:{bus}:00.0", sysfs) for bus in GPUS] == ["mlx5_1"] * 4 + NCCL_CHOICE[4:]


def test_a_down_port_is_never_picked(tmp_path):
    sysfs = fake_sysfs(tmp_path, down={"mlx5_0"})
    assert closest_nic("0000:19:00.0", sysfs) == "mlx5_1"  # the other NIC under the same switch


def test_override_wins_and_is_set_for_ucx(monkeypatch):
    monkeypatch.setenv("UCX_NET_DEVICES", "mlx5_9:1")  # also over a value set for the whole job
    override = ",".join(NCCL_CHOICE)
    assert rail_nic(5, override) == "mlx5_7"
    pin_ucx_rail(1, override)
    import os

    assert os.environ["UCX_NET_DEVICES"] == "mlx5_2:1"


def test_a_preset_ucx_net_devices_is_kept(monkeypatch):
    monkeypatch.setenv("UCX_NET_DEVICES", "mlx5_9:1")
    pin_ucx_rail(0)
    import os

    assert os.environ["UCX_NET_DEVICES"] == "mlx5_9:1"


def test_a_send_on_the_rail_is_told_apart(monkeypatch):
    import xllm.ft.rail as rail

    monkeypatch.setattr(rail, "gpu_bdf", lambda device: "0000:19:00.0")
    monkeypatch.setattr(rail, "closest_nic", lambda bdf: "mlx5_0")
    assert is_rail(0, "mlx5_0") and not is_rail(0, "mlx5_1") and is_rail(0, None)
