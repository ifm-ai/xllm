"""Read access to JSONL compressed in the zstd seekable format.

The data is split into independently compressed frames, followed by a table of their
sizes in a skippable frame:
https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md
"""
import io
import os
import struct

import numpy as np
import zstandard

SEEKABLE_MAGIC = 0x8F92EAB1
HEADER_SIZE = 8  # of the skippable frame
MAX_FRAME_HEADER_SIZE = 18  # of a compressed frame
FOOTER = struct.Struct("<IBI")  # number of frames, descriptor, seekable magic
CHECKSUM_FLAG = 0x80  # descriptor bit: table entries have a third field, a checksum
RESERVED_BITS = 0x7C  # descriptor bits that must be zero
MAX_FRAME_SIZE = 64 << 20  # decompressed; a resume decompresses up to one frame per source


class SeekableZstdFile:
    """Binary file whose offsets are those of the decompressed data."""

    def __init__(self, fpath: str):
        self._file = open(fpath, "rb")
        try:
            self._read_seek_table(fpath)
            self._check_frames(fpath)
            self.seek(0)
        except BaseException:
            self._file.close()
            raise

    def _read_seek_table(self, fpath: str) -> None:
        error = ValueError(f"No valid zstd seek table in {fpath}: see Compressed Data in xllm/data/README.md")
        file_size = os.path.getsize(fpath)
        if file_size < HEADER_SIZE + FOOTER.size:
            raise error
        self._file.seek(-FOOTER.size, os.SEEK_END)
        num_frames, descriptor, magic = FOOTER.unpack(self._file.read(FOOTER.size))
        num_fields = 3 if descriptor & CHECKSUM_FLAG else 2
        entries_size = 4 * num_fields * num_frames
        table_size = HEADER_SIZE + entries_size + FOOTER.size
        if magic != SEEKABLE_MAGIC or descriptor & RESERVED_BITS or table_size > file_size:
            raise error
        self._file.seek(-(entries_size + FOOTER.size), os.SEEK_END)
        entries = np.frombuffer(self._file.read(entries_size), dtype="<u4").reshape(-1, num_fields)
        sizes = entries[:, :2]  # compressed, decompressed
        # start of every frame, then the end of the data
        starts = np.zeros((num_frames + 1, 2), dtype=np.int64)
        np.cumsum(sizes, axis=0, dtype=np.int64, out=starts[1:])
        self._compressed_starts, self._starts = starts.T
        if self._compressed_starts[-1] + table_size != file_size:
            raise error

    def _check_frames(self, fpath: str) -> None:
        if len(self._starts) == 1:  # empty file
            return
        largest = np.diff(self._starts).max()
        if largest > MAX_FRAME_SIZE:
            raise ValueError(
                f"Frames of up to {largest} decompressed bytes in {fpath}, more than the maximum of {MAX_FRAME_SIZE}: "
                "see Compressed Data in xllm/data/README.md"
            )
        # only the first frame: a writer uses the same options for the whole file
        self._file.seek(0)
        if not zstandard.get_frame_parameters(self._file.read(MAX_FRAME_HEADER_SIZE)).has_checksum:
            raise ValueError(f"No frame checksums in {fpath}: see Compressed Data in xllm/data/README.md")

    def seek(self, pos: int) -> None:
        if not 0 <= pos <= self._starts[-1]:
            raise ValueError(f"Offset {pos} is outside the decompressed data (size {self._starts[-1]})")
        frame = np.searchsorted(self._starts, pos, side="right") - 1
        self._file.seek(int(self._compressed_starts[frame]))
        stream = zstandard.ZstdDecompressor().stream_reader(self._file, read_across_frames=True, closefd=False)
        self._stream = io.BufferedReader(stream, buffer_size=1 << 20)
        self._stream.read(int(pos - self._starts[frame]))

    def readline(self) -> bytes:
        return self._stream.readline()

    def close(self) -> None:
        self._file.close()
