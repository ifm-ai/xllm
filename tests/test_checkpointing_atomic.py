"""Regression tests for atomic checkpoint config.json commits, recovery, and commit sync."""

from __future__ import annotations

import errno
import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import xllm.checkpointing as ckpt_mod
from xllm.checkpointing import (
    _is_valid_config_json,
    _write_config_atomic,
    get_checkpoint_dir,
    get_latest_checkpoint_path,
    save_latest_checkpoint,
)
import xllm.distributed.initialize as dist_init


class _DummyCfg:
    dcp_for_optimizer = False
    fully_sharded_size = None

    def __init__(self, step: int):
        self.step = step

    def to_json(self) -> str:
        return json.dumps({"step": self.step, "model_parallel_size": 1, "slurm": {"world_size": 2}})


def _setup_fake_dist_globals(rank: int, world_size: int) -> None:
    dist_init._DATA_PARALLEL_GROUP = dist.group.WORLD
    dist_init._DATA_PARALLEL_WORLD_SIZE = world_size
    dist_init._DATA_PARALLEL_RANK = rank
    dist_init._MODEL_PARALLEL_GROUP = None
    dist_init._MODEL_PARALLEL_WORLD_SIZE = 1
    dist_init._MODEL_PARALLEL_RANK = 0
    dist_init._CONTEXT_PARALLEL_GROUP = None
    dist_init._CONTEXT_PARALLEL_WORLD_SIZE = 1
    dist_init._CONTEXT_PARALLEL_RANK = 0
    dist_init._HYBRID_SHARD_DATA_PARALLEL_GROUP = dist.group.WORLD
    dist_init._HYBRID_SHARD_DATA_PARALLEL_WORLD_SIZE = world_size


def _gloo_commit_worker(
    rank: int,
    world_size: int,
    store_path: str,
    dump_dir: str,
    mode: str,
    result_queue: mp.Queue,
) -> None:
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        _setup_fake_dist_globals(rank, world_size)
        cfg = _DummyCfg(step=10)

        def _fake_dcp_save(state, checkpoint_id, process_group):
            Path(checkpoint_id).mkdir(parents=True, exist_ok=True)
            (Path(checkpoint_id) / f"rank{rank}.bin").write_bytes(b"ok")

        real_write_atomic = ckpt_mod._write_config_atomic
        publish_ts = {}

        def _delayed_write_atomic(checkpoint_dir: Path, payload: str) -> Path:
            time.sleep(0.35)
            path = real_write_atomic(checkpoint_dir, payload)
            publish_ts["committed"] = time.monotonic()
            return path

        def _failing_replace(src, dst):
            raise OSError(errno.ENOSPC, "simulated replace failure")

        def _failing_wait(**kwargs):
            raise RuntimeError("simulated file wait timeout")

        patches = [patch.object(ckpt_mod.dist_ckpt, "save", side_effect=_fake_dcp_save)]
        if mode == "hold_before_commit" and rank == 0:
            patches.append(patch.object(ckpt_mod, "_write_config_atomic", side_effect=_delayed_write_atomic))
        elif mode == "fail_wait" and rank == 0:
            patches.append(patch.object(ckpt_mod, "wait_for_all_files_to_be_in_dir", side_effect=_failing_wait))
        elif mode == "fail_replace" and rank == 0:
            patches.append(patch.object(ckpt_mod.os, "replace", side_effect=_failing_replace))

        for p in patches:
            p.start()
        try:
            save_latest_checkpoint(
                model_state={"w": torch.zeros(2)},
                optimizer_state={"o": 1},
                training_state={"step": 10},
                dump_dir=dump_dir,
                global_rank=rank,
                world_size=world_size,
                step=10,
                hsdp_group=dist.group.WORLD,
                cfg=cfg,
                keep_last=-1,
                sleep_interval=0.01,
                timeout_folder_exists=10,
                timeout_all_shard_exists=10,
            )
            ret_ts = time.monotonic()
            cfg_exists_at_return = (get_checkpoint_dir(Path(dump_dir), 10) / "config.json").is_file()
            result_queue.put(
                {
                    "rank": rank,
                    "ok": True,
                    "ret_ts": ret_ts,
                    "committed_ts": publish_ts.get("committed"),
                    "cfg_exists_at_return": cfg_exists_at_return,
                }
            )
        except Exception as exc:
            result_queue.put(
                {
                    "rank": rank,
                    "ok": False,
                    "exc_type": type(exc).__name__,
                    "exc_msg": str(exc),
                }
            )
        finally:
            for p in reversed(patches):
                p.stop()
    finally:
        dist_init.destroy_model_parallel()
        dist.destroy_process_group()


def test_write_config_atomic_produces_valid_json_without_tmp_leftover(tmp_path: Path):
    payload = json.dumps({"step": 100, "model": {"arch": "hybrid"}})
    out = _write_config_atomic(tmp_path, payload)

    assert out == tmp_path / "config.json"
    assert out.is_file()
    assert json.loads(out.read_text(encoding="utf-8")) == {"step": 100, "model": {"arch": "hybrid"}}
    assert _is_valid_config_json(out) is True
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())


@pytest.mark.parametrize("fail_target", ["fsync", "replace"])
def test_write_config_atomic_preserves_existing_and_cleans_tmp_on_failure(
    tmp_path: Path, fail_target: str
):
    # Case 1: fresh destination leaves no final marker and no leftover temp file
    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    target_attr = "fsync" if fail_target == "fsync" else "replace"
    with patch.object(ckpt_mod.os, target_attr, side_effect=OSError(errno.EIO, f"injected {fail_target}")):
        with pytest.raises(OSError, match=f"injected {fail_target}"):
            _write_config_atomic(fresh_dir, json.dumps({"step": 1}))
    assert not (fresh_dir / "config.json").exists()
    assert list(fresh_dir.iterdir()) == []

    # Case 2: existing config.json retains exact original bytes on failure
    existing_dir = tmp_path / "existing"
    existing_dir.mkdir()
    orig_bytes = json.dumps({"step": 1, "orig": True})
    (existing_dir / "config.json").write_text(orig_bytes, encoding="utf-8")
    with patch.object(ckpt_mod.os, target_attr, side_effect=OSError(errno.EIO, f"injected {fail_target}")):
        with pytest.raises(OSError, match=f"injected {fail_target}"):
            _write_config_atomic(existing_dir, json.dumps({"step": 2, "orig": False}))
    assert (existing_dir / "config.json").read_text(encoding="utf-8") == orig_bytes
    assert [p.name for p in existing_dir.iterdir()] == ["config.json"]


@pytest.mark.parametrize("bad_payload", ["", '{"model": {"arch":', "null", "[]", "123", "{}"])
def test_recovery_rejects_malformed_or_non_object_config_json(tmp_path: Path, bad_payload: str):
    ck1 = tmp_path / "checkpoints" / "checkpoint_00000100"
    ck2 = tmp_path / "checkpoints" / "checkpoint_00000200"
    ck1.mkdir(parents=True)
    ck2.mkdir(parents=True)
    _write_config_atomic(ck1, json.dumps({"step": 100, "slurm": {"world_size": 1}}))
    (ck2 / "config.json").write_text(bad_payload, encoding="utf-8")

    assert _is_valid_config_json(ck2 / "config.json") is False

    # Nonzero rank with strict=False skips broken checkpoint without deleting it
    found_peer = get_latest_checkpoint_path(str(tmp_path), global_rank=1, strict=False)
    assert Path(found_peer) == ck1
    assert ck2.exists()

    # strict=True fails loudly on broken latest checkpoint
    with pytest.raises(RuntimeError, match="is broken"):
        get_latest_checkpoint_path(str(tmp_path), global_rank=0, strict=True)

    # Rank 0 with strict=False deletes broken checkpoint and falls back to ck1
    found_r0 = get_latest_checkpoint_path(str(tmp_path), global_rank=0, strict=False)
    assert Path(found_r0) == ck1
    assert not ck2.exists()


@pytest.mark.parametrize("err_exc", [PermissionError(errno.EACCES, "denied"), OSError(errno.EIO, "io error")])
def test_recovery_preserves_checkpoint_on_operational_read_errors(tmp_path: Path, err_exc: OSError):
    ck1 = tmp_path / "checkpoints" / "checkpoint_00000100"
    ck2 = tmp_path / "checkpoints" / "checkpoint_00000200"
    ck1.mkdir(parents=True)
    ck2.mkdir(parents=True)
    _write_config_atomic(ck1, json.dumps({"step": 100}))
    _write_config_atomic(ck2, json.dumps({"step": 200}))
    shard = ck2 / "shard.bin"
    shard.write_bytes(b"weights")

    orig_read_text = Path.read_text

    def _failing_read(self: Path, *args, **kwargs):
        if self == ck2 / "config.json":
            raise err_exc
        return orig_read_text(self, *args, **kwargs)

    with patch.object(Path, "read_text", _failing_read):
        with pytest.raises(type(err_exc)):
            get_latest_checkpoint_path(str(tmp_path), global_rank=0, strict=False)

    # Crucial: healthy checkpoint marker AND shards remain completely intact!
    assert (ck2 / "config.json").is_file()
    assert shard.is_file()


def test_save_latest_checkpoint_two_rank_gloo_waits_for_commit_before_peer_returns(tmp_path: Path):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    store_path = str(tmp_path / "gloo_store")
    dump_dir = str(tmp_path / "dump")
    procs = [
        ctx.Process(target=_gloo_commit_worker, args=(r, 2, store_path, dump_dir, "hold_before_commit", q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert not p.is_alive(), "2-rank Gloo commit worker hung"
        assert p.exitcode == 0

    results = {res["rank"]: res for res in (q.get(timeout=5), q.get(timeout=5))}
    assert results[0]["ok"] is True and results[1]["ok"] is True
    assert results[1]["cfg_exists_at_return"] is True
    assert results[1]["ret_ts"] >= results[0]["committed_ts"]


@pytest.mark.parametrize(
    ("mode", "expected_r0_exc"),
    [("fail_wait", "RuntimeError"), ("fail_replace", "OSError")],
)
def test_save_latest_checkpoint_two_rank_gloo_propagates_rank0_commit_failure(
    tmp_path: Path, mode: str, expected_r0_exc: str
):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    store_path = str(tmp_path / f"gloo_store_{mode}")
    dump_dir = str(tmp_path / f"dump_{mode}")
    procs = [
        ctx.Process(target=_gloo_commit_worker, args=(r, 2, store_path, dump_dir, mode, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert not p.is_alive(), f"Peer hung on rank-0 {mode} failure"
        assert p.exitcode == 0

    results = {res["rank"]: res for res in (q.get(timeout=5), q.get(timeout=5))}
    assert results[0]["ok"] is False and results[0]["exc_type"] == expected_r0_exc
    assert results[1]["ok"] is False and results[1]["exc_type"] == "RuntimeError"
    assert "Rank 0 failed to commit checkpoint" in results[1]["exc_msg"]


def test_save_latest_checkpoint_pruning_unlinks_old_config_before_rmtree(tmp_path: Path):
    store = dist.FileStore(str(tmp_path / "gloo_store_prune"), 1)
    dump_dir = str(tmp_path / "dump")
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        _setup_fake_dist_globals(0, 1)

        def _fake_dcp_save(state, checkpoint_id, process_group):
            Path(checkpoint_id).mkdir(parents=True, exist_ok=True)
            (Path(checkpoint_id) / "rank0.bin").write_bytes(b"ok")

        with patch.object(ckpt_mod.dist_ckpt, "save", side_effect=_fake_dcp_save):
            # Step 1 succeeds normally
            save_latest_checkpoint(
                model_state={"w": torch.zeros(2)},
                optimizer_state={"o": 1},
                training_state={"step": 1},
                dump_dir=dump_dir,
                global_rank=0,
                world_size=1,
                step=1,
                hsdp_group=dist.group.WORLD,
                cfg=_DummyCfg(step=1),
                keep_last=1,
                sleep_interval=0.01,
                timeout_folder_exists=10,
                timeout_all_shard_exists=10,
            )
            ck1 = get_checkpoint_dir(Path(dump_dir), 1)
            ck2 = get_checkpoint_dir(Path(dump_dir), 2)
            assert _is_valid_config_json(ck1 / "config.json") is True

            # Step 2 commits ck2, unlinks ck1/config.json BEFORE rmtree, then rmtree fails mid-delete
            observed = {}

            def _fault_rmtree(path):
                p = Path(path)
                observed["target"] = p
                observed["old_cfg_exists_at_rmtree"] = (p / "config.json").exists()
                observed["new_cfg_valid_at_rmtree"] = _is_valid_config_json(ck2 / "config.json")
                raise OSError(errno.EIO, "simulated crash mid-rmtree")

            with patch.object(ckpt_mod.shutil, "rmtree", side_effect=_fault_rmtree):
                with pytest.raises(OSError, match="simulated crash mid-rmtree"):
                    save_latest_checkpoint(
                        model_state={"w": torch.zeros(2)},
                        optimizer_state={"o": 2},
                        training_state={"step": 2},
                        dump_dir=dump_dir,
                        global_rank=0,
                        world_size=1,
                        step=2,
                        hsdp_group=dist.group.WORLD,
                        cfg=_DummyCfg(step=2),
                        keep_last=1,
                        sleep_interval=0.01,
                        timeout_folder_exists=10,
                        timeout_all_shard_exists=10,
                    )

        assert observed["target"] == ck1
        assert observed["old_cfg_exists_at_rmtree"] is False
        assert observed["new_cfg_valid_at_rmtree"] is True
        # Strict discovery still selects the newly committed step 2 checkpoint cleanly
        assert Path(get_latest_checkpoint_path(dump_dir, global_rank=0, strict=True)) == ck2
    finally:
        dist_init.destroy_model_parallel()
        dist.destroy_process_group()
