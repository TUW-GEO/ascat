# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 TU Wien
# SPDX-FileContributor: For a full list of authors, see the AUTHORS file.

"""
Record structure of EPS native products, without an XML template.

EPS products ("EPS programme generic product format specification",
EPS.GGS.SPE.96167) are a sequence of records, each starting with a 20-byte
generic record header (GRH). The header records (MPHR, SPHR, IPR, GEADR, VEADR,
VIADR) come first, the measurement data records (MDR, record class 8) follow;
in ASCAT products all MDRs of a file have one size.

The functions here locate the records of a file held in memory (a memory-mapped
.nat file, or a .zip / .gz member inflated into a buffer) so that a reader with
a fixed MDR layout can view all MDRs with one structured numpy dtype. They are
used by :mod:`ascat.read_native.eps_szf_fast`.

Zip members are inflated in a background thread (:class:`ZipInflater`), so a
reader can convert the first records while the rest is still inflated. zlib-ng
is used if installed (``pip install "ascat[fast]"``), otherwise zlib; both release
the GIL while inflating.
"""

import gzip
import mmap
import struct
import threading
import zipfile
import zlib
from pathlib import Path

import numpy as np

try:  # zlib-ng inflates ~1.3x faster than zlib
    from zlib_ng import zlib_ng as _inflate
except ImportError:  # pragma: no cover
    _inflate = zlib

GRH_SIZE = 20
MDR_CLASS = 8
MPHR_CLASS = 1
DUMMY_GROUP = 13  # instrument group of dummy MDRs (data gaps)

GRH = np.dtype(
    [
        ("record_class", "u1"),
        ("instrument_group", "u1"),
        ("record_subclass", "u1"),
        ("record_subclass_version", "u1"),
        ("record_size", ">u4"),
        ("start_day", ">u2"),
        ("start_ms", ">u4"),
        ("stop_day", ">u2"),
        ("stop_ms", ">u4"),
    ]
)


def load_bytes(path):
    """
    Content of an EPS native file.

    Parameters
    ----------
    path : str or pathlib.Path
        .nat (memory-mapped, read-only), .zip (its .nat member) or .gz file.

    Returns
    -------
    buf : mmap.mmap, bytes or numpy.ndarray
        File content.
    """
    path = Path(path)
    if path.suffix == ".zip":
        return ZipInflater(path).result()
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            return fh.read()
    with path.open("rb") as fh:
        return mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)


def _zip_member(path):
    """ZipInfo of the single .nat member and the byte offset of its data."""
    with zipfile.ZipFile(path) as zf:
        infos = [i for i in zf.infolist() if i.filename.endswith(".nat")]
    if len(infos) != 1:
        msg = f"{path}: expected one .nat member, found {[i.filename for i in infos]}"
        raise ValueError(msg)
    info = infos[0]
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        msg = f"{path}: compression type {info.compress_type} not supported"
        raise ValueError(msg)
    with path.open("rb") as fh:
        fh.seek(info.header_offset)
        head = fh.read(30)
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    return info, info.header_offset + 30 + name_len + extra_len


class ZipInflater:
    """
    Inflate the .nat member of a zip file in a background thread.

    The member is inflated in pieces into a preallocated buffer, so that the
    first records can be used while the rest is still read and inflated. Size
    and CRC are checked at the end.

    Attributes
    ----------
    buf : numpy.ndarray
        uint8 buffer of the member size.
    size : int
        Member size [bytes].
    """

    def __init__(self, path, chunk=4 << 20):
        """
        Start inflating.

        Parameters
        ----------
        path : str or pathlib.Path
            Zip file with one .nat member.
        chunk : int, optional
            Compressed bytes read per step (default: 4 MB).
        """
        path = Path(path)
        info, start = _zip_member(path)
        self.size = info.file_size
        self.buf = np.empty(self.size, np.uint8)
        self._done = 0
        self._finished = False
        self._error = None
        self._cond = threading.Condition()
        self._thread = threading.Thread(
            target=self._run, args=(path, info, start, chunk), daemon=True
        )
        self._thread.start()

    def _run(self, path, info, start, chunk):
        try:
            out = memoryview(self.buf)
            dec = (
                None
                if info.compress_type == zipfile.ZIP_STORED
                else _inflate.decompressobj(-15)
            )
            crc = 0
            pos = 0
            with path.open("rb") as fh:
                fh.seek(start)
                left = info.compress_size
                while left or dec is not None:
                    if left:
                        comp = fh.read(min(chunk, left))
                        left -= len(comp)
                        data = dec.decompress(comp) if dec is not None else comp
                    else:
                        data = dec.flush()
                        dec = None
                    if pos + len(data) > self.size:
                        msg = f"{path}: {info.filename} larger than its header says"
                        raise ValueError(msg)
                    out[pos : pos + len(data)] = data
                    crc = _inflate.crc32(data, crc)
                    pos += len(data)
                    with self._cond:
                        self._done = pos
                        self._cond.notify_all()
            if pos != self.size or crc != info.CRC:
                msg = f"{path}: {info.filename} failed the size / CRC check"
                raise ValueError(msg)
        except BaseException as e:  # noqa: BLE001
            self._error = e
        finally:
            with self._cond:
                self._finished = True
                self._cond.notify_all()

    def wait(self, n):
        """
        Block until the first n bytes of the buffer are inflated.

        Parameters
        ----------
        n : int
            Number of bytes.
        """
        with self._cond:
            self._cond.wait_for(lambda: self._done >= n or self._finished)
        if self._error is not None:
            raise self._error
        if self._done < n:
            msg = f"member has {self._done} bytes, {n} needed"
            raise ValueError(msg)

    def result(self):
        """
        Whole buffer, after the size and CRC check.

        Returns
        -------
        buf : numpy.ndarray
            uint8 buffer.
        """
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self.buf


def record_size(buf, pos):
    """
    record_size of the generic record header at byte position pos.

    Parameters
    ----------
    buf : bytes, mmap.mmap or numpy.ndarray
        File content.
    pos : int
        Byte position of a record.

    Returns
    -------
    size : int
        Record size [bytes].
    """
    return int.from_bytes(bytes(buf[pos + 4 : pos + 8]), "big")


def first_mdr(buf, wait):
    """
    Byte offset of the first MDR, walking the header records.

    Parameters
    ----------
    buf : numpy.ndarray
        File content (possibly still being filled).
    wait : callable
        wait(n) returns once the first n bytes of buf are available.

    Returns
    -------
    pos : int
        Byte offset of the first MDR.
    """
    pos = 0
    while True:
        wait(pos + GRH_SIZE)
        if buf[pos] == MDR_CLASS:
            return pos
        size = record_size(buf, pos)
        wait(pos + size)
        pos += size


def parse_mphr(buf):
    """
    Main product header record (first record) as strings.

    Parameters
    ----------
    buf : bytes, mmap.mmap or numpy.ndarray
        File content.

    Returns
    -------
    mphr : dict
        {key: value} of the MPHR, values as stripped strings.
    """
    if buf[0] != MPHR_CLASS:
        msg = "file does not start with a main product header record"
        raise ValueError(msg)
    text = bytes(buf[GRH_SIZE : record_size(buf, 0)]).decode("ascii", errors="replace")
    out = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def _grh_at(buf, offs):
    """Generic record headers at the given byte offsets."""
    raw = np.frombuffer(buf, np.uint8)
    return raw[offs[:, None] + np.arange(GRH_SIZE)].view(GRH)[:, 0]


def mdr_offsets(buf, mdr_size):
    """
    Byte offsets of the MDRs (dummy MDRs excluded).

    Fast path: the header records are walked until the first MDR; from there
    all records are taken as MDRs of mdr_size, which is checked on their
    headers. If the check fails (other records between the MDRs, other sizes),
    every record header is walked.

    Parameters
    ----------
    buf : bytes, mmap.mmap or numpy.ndarray
        File content.
    mdr_size : int
        Expected MDR size [bytes].

    Returns
    -------
    offs : numpy.ndarray
        Byte offsets (int64).
    """
    pos = 0
    n_buf = len(buf)
    while pos < n_buf and buf[pos] != MDR_CLASS:
        pos += record_size(buf, pos)
    n, rem = divmod(n_buf - pos, mdr_size)
    if rem == 0 and n > 0:
        offs = pos + mdr_size * np.arange(n, dtype=np.int64)
        heads = np.frombuffer(buf, np.uint8)
        ok = (heads[offs] == MDR_CLASS).all()
        sizes = np.frombuffer(buf, GRH, count=1, offset=pos)["record_size"]
        if ok and int(sizes[0]) == mdr_size:
            grh = _grh_at(buf, offs)
            if (grh["record_size"] == mdr_size).all():
                return offs[grh["instrument_group"] != DUMMY_GROUP]
    offs = []
    pos = 0
    while pos < n_buf:
        size = record_size(buf, pos)
        if buf[pos] == MDR_CLASS and buf[pos + 1] != DUMMY_GROUP:
            if size != mdr_size:
                msg = f"MDR at byte {pos} has {size} bytes, expected {mdr_size}"
                raise ValueError(msg)
            offs.append(pos)
        pos += size
    return np.asarray(offs, dtype=np.int64)


def mdr_view(buf, dtype, offs):
    """
    MDRs as a structured array.

    Contiguous MDRs are viewed without copying; otherwise the records are
    gathered.

    Parameters
    ----------
    buf : bytes, mmap.mmap or numpy.ndarray
        File content.
    dtype : numpy.dtype
        Structured dtype with itemsize = MDR size.
    offs : numpy.ndarray
        Byte offsets of the MDRs.

    Returns
    -------
    mdr : numpy.ndarray
        Structured array, one element per MDR.
    """
    if len(offs) == 0:
        return np.empty(0, dtype)
    if np.all(np.diff(offs) == dtype.itemsize):
        return np.frombuffer(buf, dtype, count=len(offs), offset=int(offs[0]))
    raw = np.frombuffer(buf, np.uint8)
    rows = raw[offs[:, None] + np.arange(dtype.itemsize)]
    return rows.view(dtype)[:, 0]
