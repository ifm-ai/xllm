import json
import struct

import numpy as np
import pytest

zstandard = pytest.importorskip("zstandard")

from tests.data.test_local_resume import _Tokenizer
from xllm.data.dataloader import MultiSourceDataLoader
from xllm.data.dataset_streamer.data_iterator import seekable_zstd
from xllm.data.dataset_streamer.data_iterator.data_iterator import JSONLFolderIterator
from xllm.data.dataset_streamer.data_iterator.reader import JSONLReader

FRAME_SIZE = 64  # lines cross frames, and some are longer than one


def _compress(src, dst, table_checksums=False, frame_checksums=True):
    """Write src in the zstd seekable format, optionally with the checksum field in the table."""
    data = src.read_bytes()
    compressor = zstandard.ZstdCompressor(write_checksum=frame_checksums)
    frames, entries = b"", b""
    for start in range(0, len(data), FRAME_SIZE):
        frame = compressor.compress(data[start:start + FRAME_SIZE])
        frames += frame
        entries += struct.pack("<II", len(frame), len(data[start:start + FRAME_SIZE]))
        if table_checksums:
            entries += struct.pack("<I", 0xFFFFFFFF)  # the reader ignores it: frames have their own
    num_frames = -(-len(data) // FRAME_SIZE)
    footer = struct.pack("<IBI", num_frames, 0x80 if table_checksums else 0, 0x8F92EAB1)
    header = struct.pack("<II", 0x184D2A5E, len(entries) + len(footer))
    dst.write_bytes(frames + header + entries + footer)


@pytest.fixture
def dirs(tmp_path):
    """The same two chunks, uncompressed and compressed; chunk 1 has checksums in its table."""
    plain, compressed = tmp_path / "plain", tmp_path / "zst"
    plain.mkdir()
    compressed.mkdir()
    rng = np.random.RandomState(0)
    for chunk in range(2):
        name = f"data.chunk{chunk}.jsonl"
        with open(plain / name, "w", encoding="utf-8") as handle:
            for idx in range(40):
                text = f"{chunk}-{idx}-é中" + "x" * rng.randint(0, 100)
                handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        _compress(plain / name, compressed / f"{name}.zst", table_checksums=chunk == 1)
    return plain, compressed


def _build_loader(data_dir, packing_type):
    return MultiSourceDataLoader(
        tokenizer=_Tokenizer(), data_mix_str=f"{data_dir}:1.0:text:text", seq_len=4, batch_size=1,
        num_buffered_seq=64, world_rank=0, world_size=1, packing_type=packing_type,
    )


def _records(reader):
    return [(inst.raw_data, inst.file_pos, inst.line_num) for inst in reader]


def _assert_same_tokens(expected, actual):
    for name in ("x", "y", "mask"):
        assert np.array_equal(getattr(expected, name), getattr(actual, name))


@pytest.mark.parametrize("packing_type", ["simple", "bestfit"])
def test_batches_and_resume_match_uncompressed(dirs, packing_type):
    # 1500 batches of 4 tokens: both chunks and the start of a second repetition
    plain, compressed = (_build_loader(path, packing_type) for path in dirs)
    restored = None
    try:
        for step in range(1500):
            if step == 700:
                state = compressed.get_state()
                restored = _build_loader(dirs[1], packing_type)
                restored.set_state(state)
            expected = next(plain)
            _assert_same_tokens(expected, next(compressed))
            if restored is not None:
                _assert_same_tokens(expected, next(restored))
        assert compressed.get_state()["assembler"]["active_start_state"][str(dirs[1])]["data_iterator"]["repetition"] > 0
    finally:
        for loader in (plain, compressed, restored):
            if loader is not None:
                loader.close()


@pytest.mark.parametrize("chunk", [0, 1])
@pytest.mark.parametrize("world_rank", [0, 1, 2])
def test_reader_resumes_at_every_line(dirs, world_rank, chunk):
    plain, compressed = str(dirs[0] / f"data.chunk{chunk}.jsonl"), str(dirs[1] / f"data.chunk{chunk}.jsonl.zst")
    expected = _records(JSONLReader(plain, world_rank, 3))
    reader = JSONLReader(compressed, world_rank, 3)
    states = [reader.get_state()]
    for _ in expected:
        next(reader)
        states.append(reader.get_state())
    for done, state in enumerate(states):
        resumed = JSONLReader(compressed, world_rank, 3)
        resumed.set_state(state)
        assert _records(resumed) == expected[done:]


def test_seek_to_the_end_and_empty_file(dirs, tmp_path):
    compressed = str(dirs[1] / "data.chunk0.jsonl.zst")
    reader = JSONLReader(compressed, 0, 1)
    size = (dirs[0] / "data.chunk0.jsonl").stat().st_size
    reader.set_state({"file_pos": size, "line_num": 40})
    assert _records(reader) == []
    with pytest.raises(ValueError, match="outside the decompressed data"):
        JSONLReader(compressed, 0, 1).set_state({"file_pos": size + 1, "line_num": 41})

    (tmp_path / "empty.jsonl").touch()
    _compress(tmp_path / "empty.jsonl", tmp_path / "empty.jsonl.zst")
    assert _records(JSONLReader(str(tmp_path / "empty.jsonl.zst"), 0, 1)) == []


def test_rejects_files_without_valid_seek_table(dirs, tmp_path):
    good = (dirs[1] / "data.chunk0.jsonl.zst").read_bytes()
    plain_zstd = zstandard.ZstdCompressor().compress((dirs[0] / "data.chunk0.jsonl").read_bytes())
    path = tmp_path / "bad.jsonl.zst"
    for data in (plain_zstd, good[:-1], good[10:], b""):
        path.write_bytes(data)
        with pytest.raises(ValueError, match="No valid zstd seek table"):
            JSONLReader(str(path), 0, 1)


def test_bad_later_file_fails_at_startup(dirs):
    path = dirs[1] / "data.chunk1.jsonl.zst"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="No valid zstd seek table in .*chunk1"):
        _build_loader(dirs[1], "simple")


def test_rejects_large_frames(dirs, monkeypatch):
    monkeypatch.setattr(seekable_zstd, "MAX_FRAME_SIZE", FRAME_SIZE)
    _build_loader(dirs[1], "simple").close()
    monkeypatch.setattr(seekable_zstd, "MAX_FRAME_SIZE", FRAME_SIZE - 1)
    with pytest.raises(ValueError, match="Frames of up to 64 decompressed bytes in .*chunk0"):
        _build_loader(dirs[1], "simple")


def test_rejects_frames_without_checksums(dirs):
    _compress(dirs[0] / "data.chunk1.jsonl", dirs[1] / "data.chunk1.jsonl.zst", frame_checksums=False)
    with pytest.raises(ValueError, match="No frame checksums in .*chunk1"):
        _build_loader(dirs[1], "simple")


def test_damaged_data_is_detected(dirs):
    path = dirs[1] / "data.chunk0.jsonl.zst"
    data = bytearray(path.read_bytes())
    data[len(data) // 3] ^= 0x10
    path.write_bytes(data)
    with pytest.raises(zstandard.ZstdError):
        _records(JSONLReader(str(path), 0, 1))


def test_rejects_directory_with_both_versions(dirs):
    (dirs[1] / "data.chunk1.jsonl").touch()
    with pytest.raises(ValueError, match="both uncompressed and as .zst"):
        JSONLFolderIterator(str(dirs[1]), 0, 1)
