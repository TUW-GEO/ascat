# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 TU Wien
# SPDX-FileContributor: For a full list of authors, see the AUTHORS file.

"""
Fast reader for ASCAT Level 1b SZF (full resolution) EPS native files.

The MDR layout of each supported format major version (11, 12 and 13) is
written out below (offsets, types and scale factors from the EPS format
descriptions eps_ascatl1bszf_7.0.xml, eps_ascatl1bszf_9.0.xml and
eps_ascatl1bszf_13.1.xml in
``ascat/read_native/formats``), so no XML template is parsed. All MDRs are
viewed with one structured numpy dtype that holds only the requested fields;
16-bit fields are scaled with precomputed 65 536-entry tables, 32-bit fields in
cache-sized blocks, the fields are converted in parallel threads and zip
members are converted while they are still inflated
(:class:`ascat.read_native.eps_records.ZipInflater`).

Two interfaces:

:func:`read_szf`
    Data per line, node fields of shape (lines, 192), NaN for fill and
    out-of-range values (:class:`Szf`). The fastest way to read many files
    (:func:`read_many`). A format 11 MDR holds one line of each of the six
    beams with 256 echoes; it is returned as six lines of shape (256,).

:func:`read_eps_l1b_szf`
    The generic output of :func:`ascat.read_native.eps_native.read_eps_l1b`
    (``generic=True``): one masked structured array (or xarray.Dataset) per
    beam with one observation per node, the same fields, dtypes, fill values
    and masks. Used by :class:`AscatL1bEpsSzfFileFast`. Other products,
    format versions and ``generic=False`` are passed on to read_eps_l1b.

Conventions as the generic ascat format: sigma0 [dB], angles [deg], lon in
[-180, 180], azimuth in [0, 360], as_des_pass 0 ascending / 1 descending from
sat_track_azi < 270, swath_indicator 0 left / 1 right, f_usable 0 / 1 / 2
(nominal / slightly / severely degraded) from the flag fields (format 12: the
five flag fields RF1, RF2, PL, GEN1, GEN2, combined into the format 13
flagfield as ascat gen_flagfield).

Differences to read_eps_l1b: dummy MDRs (data gaps) are left out; under the
mask, the data of the generic output hold NaN (float fields) or the fill value
rather than the out-of-range value of the file.

Format 11, which read_eps_l1b does not read: the flags it shares with format 12
(by name) have the format 12 categories and flagfield bits, its other flags
(CAT_11) count as nominal; f_land is 0 / 1 from the F_LAND bit; the echoes
without data (fill values) are masked.
"""

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import xarray as xr

from ascat.read_native import eps_records as eps
from ascat.read_native.eps_native import AscatL1bEpsFile, read_eps_l1b
from ascat.utils import mask_dtype_nans, netcdf_attrs

NODES = 192  # nodes per line of formats 12 and 13 (format 11: 256 echoes)
BEAMS = ("lf-vv", "lm-vv", "la-vv", "rf-vv", "rm-vv", "ra-vv")  # beam_number 1-6

# MDR layout: name -> (offset, type, shape, scale factor); shape () per line,
# (NODES,) per node. A format 11 MDR holds the lines of all six beams:
# shape (6,) per line, (6, 256) per echo.
_L, _N = (), (NODES,)
_COMMON = {
    "degraded_inst_mdr": (20, "u1", _L, 1),
    "degraded_proc_mdr": (21, "u1", _L, 1),
    "utc_day": (22, ">u2", _L, 1),
    "utc_ms": (24, ">u4", _L, 1),
    "sat_track_azi": (28, ">u2", _L, 100),
    "as_des_pass_eps": (30, "u1", _L, 1),
    "beam_number": (31, "u1", _L, 1),
    "sigma0_full": (32, ">i4", _N, 10**6),
    "inc_angle_full": (800, ">u2", _N, 100),
    "azi_angle_full": (1184, ">i2", _N, 100),
    "latitude_full": (1568, ">i4", _N, 10**6),
    "longitude_full": (2336, ">i4", _N, 10**6),
}
LAYOUT_12 = _COMMON | {
    "land_frac": (3104, ">u2", _N, 100),
    "flagfield_rf1": (3488, "u1", _L, 1),
    "flagfield_rf2": (3489, "u1", _L, 1),
    "flagfield_pl": (3490, "u1", _L, 1),
    "flagfield_gen1": (3491, "u1", _L, 1),
    "flagfield_gen2": (3492, "u1", _N, 1),
}
LAYOUT_13 = _COMMON | {
    "lcr": (3104, ">u2", _N, 10**4),
    "flagfield": (3488, ">u4", _N, 1),
}
# format 11 (eps_ascatl1bszf_7.0.xml); UTC_LOCALISATION is a CDS long time.
# SAT_TRACK_AZI is scaled by 10^2 as in format 12, not by the 10^4 of the XML:
# the raw values have the format 12 range and only 10^2 matches AS_DES_PASS.
_B, _E = (6,), (6, 256)
UTC_11 = np.dtype([("day", ">u2"), ("ms", ">u4"), ("us", ">u2")])
LAYOUT_11 = {
    "utc_localisation": (20, UTC_11, _B, 1),
    "sat_track_azi": (68, ">i4", _B, 100),
    "as_des_pass_eps": (116, "u1", _B, 1),
    "beam_number": (122, "u1", _B, 1),
    "sigma0_full": (128, ">i4", _E, 10**6),
    "inc_angle_full": (6272, ">i4", _E, 10**6),
    "azi_angle_full": (12416, ">i4", _E, 10**6),
    "latitude_full": (18560, ">i4", _E, 10**6),
    "longitude_full": (24704, ">i4", _E, 10**6),
    "flagfield_sin": (40064, "u1", _B, 1),
    "flagfield_rf": (40070, "u1", _B, 1),
    "flagfield_pl": (40076, "u1", _B, 1),
    "flagfield_gen1": (40082, "u1", _B, 1),
    "flagfield_gen2": (40088, "u1", _E, 1),
}
LAYOUTS = {11: LAYOUT_11, 12: LAYOUT_12, 13: LAYOUT_13}
MDR_SIZE = {11: 41624, 12: 3684, 13: 4256}
FLAGS_12 = ("flagfield_rf1", "flagfield_rf2", "flagfield_pl", "flagfield_gen1",
            "flagfield_gen2")
FLAGS_11 = ("flagfield_sin", "flagfield_rf", "flagfield_pl", "flagfield_gen1",
            "flagfield_gen2")

# output name -> (raw field, valid range); NaN outside (as ascat generic)
SCALED = {
    "sig": ("sigma0_full", (-50.0, 50.0)),
    "inc": ("inc_angle_full", (0.0, 90.0)),
    "azi": ("azi_angle_full", (0.0, 360.0)),
    "lat": ("latitude_full", (-90.0, 90.0)),
    "lon": ("longitude_full", (-180.0, 180.0)),
    "lcr": ("lcr", (0.0, np.inf)),
    "f_land": ("land_frac", (0.0, 1.0)),
    "sat_track_azi": ("sat_track_azi", (0.0, 360.0)),
}
FILL = {"i4": -(2**31), "u2": 2**16 - 1, "i2": -(2**15), "u4": 2**32 - 1}
DEFAULT_FIELDS = (
    "time",
    "orbit_nr",
    "beam_number",
    "swath_indicator",
    "as_des_pass",
    "sat_track_azi",
    "sig",
    "inc",
    "azi",
    "lat",
    "lon",
    "flagfield",
    "f_usable",
)

# format 13 flagfield bits (EPS.MIS.SPE.97233): amber = slightly degraded,
# red = severely degraded (as ascat set_flags_fmv13)
AMBER_BITS = (0, 1, 3, 7, 12, 15)
RED_BITS = (2, 4, 5, 6, 8, 9, 10, 13, 17)
NOISE_OOL_BIT = 6
# format 12: category of bits 0-7 of each flag field (as ascat set_flags) and
# their bit in the format 13 flagfield (as ascat gen_flagfield)
CAT_12 = {
    "flagfield_rf1": (1, 1, 2, 1, 2, 0, 0, 0),
    "flagfield_rf2": (2, 2, 0, 0, 0, 0, 0, 0),
    "flagfield_pl": (2, 2, 2, 2, 0, 0, 0, 0),
    "flagfield_gen1": (0, 2, 0, 0, 0, 0, 0, 0),
    "flagfield_gen2": (1, 0, 2, 0, 0, 0, 0, 0),
}
BITS_12 = {
    "flagfield_rf1": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4},
    "flagfield_rf2": {0: 5, 1: 6, 2: 7},
    "flagfield_pl": {1: 8, 2: 9, 3: 10, 4: 11},
    "flagfield_gen1": {0: 12, 1: 13, 6: 14},
    "flagfield_gen2": {0: 15, 1: 16, 2: 17, 3: 18},
}
# format 11, the same for the flags it shares with format 12 (by name); its
# other flags count as nominal and are not in the flagfield. The bits are
# listed most significant first in eps_ascatl1bszf_7.0.xml:
#   sin  0 F_ECHO 1 M_ECHO 2 C_ECHO 3 I_ECHO 4 F_NOISE 5 M_NOISE 6 C_NOISE
#        7 I_NOISE
#   rf   0 F_PG 1 V_PG 2 F_EXT_PG 3 F_FILTER 4 V_FILTER 5 F_EXT_FILTER
#        6 F_TEL_FILTER
#   pl   0 F_ORBIT 1 F_ATTITUDE 2 F_OMEGA 3 F_MAN 4 F_DSL
#   gen1 0 F_E_TEL_PRES 1 F_TEL_IR (format 12 F_E_TEL_IR) 2 F_CE 3 V_CE 4 F_OA
#        5 F_TEL
#   gen2 0 F_S_A 1 F_LAND
CAT_11 = {
    "flagfield_sin": (0, 0, 0, 0, 1, 0, 0, 0),
    "flagfield_rf": (1, 2, 0, 1, 2, 0, 0, 0),
    "flagfield_pl": (2, 2, 2, 2, 0, 0, 0, 0),
    "flagfield_gen1": (0, 2, 0, 0, 0, 0, 0, 0),
    "flagfield_gen2": (1, 0, 0, 0, 0, 0, 0, 0),
}
BITS_11 = {
    "flagfield_sin": {4: 0},
    "flagfield_rf": {0: 1, 1: 2, 3: 3, 4: 4},
    "flagfield_pl": {1: 8, 2: 9, 3: 10},
    "flagfield_gen1": {0: 12, 1: 13},
    "flagfield_gen2": {0: 15, 1: 16},
}
F_LAND_BIT_11 = 1  # of flagfield_gen2
FLAG_TABLES = {11: (FLAGS_11, CAT_11, BITS_11), 12: (FLAGS_12, CAT_12, BITS_12)}
ORBIT_S = 6082.0  # orbit duration [s]
SVT_TO_ORBIT_START_S = 1520.5  # state vector time - orbit start [s]
SAT_ID = np.array([4, 3, 5])  # spacecraft_id 1-3 (Metop-B, A, C) -> sat_id


@dataclass
class Szf:
    """
    SZF data of one file.

    Attributes
    ----------
    data : dict of numpy.ndarray
        Fields per line, shape (lines,) or (lines, nodes); 192 nodes, 256
        echoes in format 11.
    metadata : dict
        Metadata (as read_eps_l1b).
    """

    data: dict
    metadata: dict = field(default_factory=dict)

    def __getitem__(self, name):
        return self.data[name]

    def beam(self, name):
        """
        Lines of one beam.

        Parameters
        ----------
        name : str
            "lf-vv", "lm-vv", "la-vv", "rf-vv", "rm-vv" or "ra-vv".

        Returns
        -------
        data : dict of numpy.ndarray
            Fields of the beam's lines.
        """
        sel = self.data["beam_number"] == BEAMS.index(name) + 1
        return {k: v[sel] for k, v in self.data.items()}


@lru_cache(maxsize=None)
def _flag_luts_13(ignore_noise_ool):
    """f_usable of flagfield bits 0-9 and 10-19 (1024 entries each)."""
    cat = np.zeros(20, np.int8)
    cat[list(AMBER_BITS)] = 1
    cat[list(RED_BITS)] = 2
    if ignore_noise_ool:
        cat[NOISE_OOL_BIT] = 0
    v = np.arange(1024)
    bits = (v[:, None] >> np.arange(10)) & 1
    return ((bits * cat[:10]).max(1).astype(np.int8),
            (bits * cat[10:]).max(1).astype(np.int8))


def f_usable(flagfield, ignore_noise_ool=False):
    """
    Summary flag 0 / 1 / 2 from a format 13 flagfield.

    The same as ascat set_flags_fmv13 (bits 0-19), with two 1024-entry tables.

    Parameters
    ----------
    flagfield : numpy.ndarray
        Format 13 flagfield.
    ignore_noise_ool : bool, optional
        Do not count "noise out of limits" as a red flag (default: False).

    Returns
    -------
    f_usable : numpy.ndarray
        0 nominal, 1 slightly degraded, 2 severely degraded (int8).
    """
    lo, hi = _flag_luts_13(ignore_noise_ool)
    flag = flagfield.astype(np.uint32)
    return np.maximum(lo[flag & 1023], hi[(flag >> 10) & 1023])


@lru_cache(maxsize=None)
def _flag_luts_8bit(major, name, ignore_noise_ool):
    """Category and format 13 bits (256 entries each) of a 8-bit flag field."""
    _, cats, bits_13 = FLAG_TABLES[major]
    cat = np.array(cats[name], np.int8)
    if ignore_noise_ool and (major, name) == (12, "flagfield_rf2"):
        cat[1] = 0
    v = np.arange(256)
    bits = (v[:, None] >> np.arange(8)) & 1
    new = np.zeros(256, np.uint32)
    for sbit, tbit in bits_13[name].items():
        new |= (bits[:, sbit].astype(np.uint32) << tbit)
    return (bits * cat).max(1).astype(np.int8), new


def mdr_dtype(layout, names, size):
    """
    Structured dtype of the named MDR fields only (other bytes skipped).

    Parameters
    ----------
    layout : dict
        MDR layout (LAYOUTS).
    names : list of str
        Raw fields.
    size : int
        MDR size [bytes].

    Returns
    -------
    dtype : numpy.dtype
        Structured dtype with itemsize = size.
    """
    formats = [(layout[n][1], layout[n][2]) if layout[n][2] else layout[n][1]
               for n in names]
    return np.dtype({"names": names, "formats": formats,
                     "offsets": [layout[n][0] for n in names], "itemsize": size})


def _needed(fields, layout):
    need = set()
    for f in fields:
        if f == "f_land" and _land_from_flag(layout):
            need.add("flagfield_gen2")
        elif f in SCALED:
            if SCALED[f][0] not in layout:
                msg = f"field {f!r} not in this format version"
                raise KeyError(msg)
            need.add(SCALED[f][0])
        elif f in ("time", "orbit_nr"):
            need |= ({"utc_localisation"} if "utc_localisation" in layout
                     else {"utc_day", "utc_ms"})
        elif f in ("beam_number", "swath_indicator"):
            need.add("beam_number")
        elif f == "as_des_pass":
            need.add("sat_track_azi")
        elif f in ("flagfield", "f_usable", "f_usable_user"):
            need |= {n for n in layout if n.startswith("flagfield")}
        elif f in layout:
            need.add(f)
        else:
            msg = f"unknown field {f!r}"
            raise KeyError(msg)
    return sorted(need, key=lambda n: layout[n][0])


def _scaled(raw, scale):
    """Raw / scale in float64 (as ascat) and the fill-value mask."""
    fill = FILL.get(raw.dtype.str[1:])
    bad = raw == fill if fill is not None else np.zeros(raw.shape, bool)
    return raw.astype(np.float64) / scale, bad


def _finish(f, val, bad):
    """Wrap lon / azi, cast to float32, fill and out-of-range values to NaN."""
    rng = SCALED[f][1]
    if f == "lon":
        val[(val > 180.0) & ~bad] -= 360.0  # noqa: PLR2004
    if f == "azi":
        val[(val < 0.0) & ~bad] += 360.0
    val = val.astype(np.float32)
    val[bad | (val < rng[0]) | (val > rng[1])] = np.nan
    return val


SCALE_BLOCK = 256  # lines per block for 32-bit fields (float64 temporaries in cache)


@lru_cache(maxsize=None)
def _lut16(f, typ, scale):
    """float32 value of every 16-bit raw value (index: raw bits as uint16)."""
    raw = np.arange(2**16, dtype=np.uint16).view(np.dtype(typ).newbyteorder("="))
    val, bad = _scaled(raw, scale)
    return _finish(f, val, bad)


def _flags_8bit(mdr, major, kind, ignore_noise_ool):
    """flagfield (uint32) or f_usable (int8) of format 11 or 12, per node."""
    shape = mdr["flagfield_gen2"].shape
    out = None
    for name in FLAG_TABLES[major][0]:
        cat, new = _flag_luts_8bit(major, name, ignore_noise_ool)
        v = (new if kind == "flagfield" else cat)[mdr[name]]
        if v.ndim < len(shape):
            v = v[..., None]
        out = v if out is None else (out | v if kind == "flagfield"
                                     else np.maximum(out, v))
    return np.broadcast_to(out, shape).copy()


def _land_from_flag(layout):
    """f_land from the F_LAND bit (format 11: no land fraction)."""
    return "land_frac" not in layout and "flagfield_sin" in layout


def _convert(f, mdr, layout, major, ignore_noise_ool):
    """One output field from the MDR view (time / orbit_nr are done later)."""
    if f == "f_land" and _land_from_flag(layout):
        return ((mdr["flagfield_gen2"] >> F_LAND_BIT_11) & 1).astype(np.float32)
    if f in SCALED:
        name = SCALED[f][0]
        _, typ, _, scale = layout[name]
        if np.dtype(typ).itemsize == 2:  # noqa: PLR2004
            return _lut16(f, typ, scale)[mdr[name].astype(np.uint16)]
        raw = mdr[name]
        out = np.empty(raw.shape, np.float32)
        for i in range(0, len(raw), SCALE_BLOCK):
            out[i : i + SCALE_BLOCK] = _finish(
                f, *_scaled(raw[i : i + SCALE_BLOCK], scale))
        return out
    if f == "beam_number":
        return mdr["beam_number"].astype(np.int8)
    if f == "swath_indicator":
        return (mdr["beam_number"] > 3).astype(np.int8)  # noqa: PLR2004
    if f == "as_des_pass":
        scale = layout["sat_track_azi"][3]
        return (mdr["sat_track_azi"] / scale < 270.0).astype(np.uint8)  # noqa: PLR2004
    if f in ("flagfield", "f_usable", "f_usable_user"):
        noise = ignore_noise_ool if f == "f_usable_user" else False
        if "flagfield" not in layout:
            return _flags_8bit(mdr, major,
                               "flagfield" if f == "flagfield" else "f_usable",
                               noise)
        if f == "flagfield":
            return mdr["flagfield"].astype(np.uint32)
        return f_usable(mdr["flagfield"], noise)
    if f == "_time":
        if "utc_localisation" in layout:
            utc = mdr["utc_localisation"]
            day, ms = utc["day"], utc["ms"]
        else:
            day, ms = mdr["utc_day"], mdr["utc_ms"]
        return (np.datetime64("2000-01-01", "ms")
                + day.astype("timedelta64[D]") + ms.astype("timedelta64[ms]"))
    if f in layout:
        return mdr[f].astype(mdr[f].dtype.newbyteorder("="))
    return None


def _format(mphr, path):
    """Format major version, MDR layout and MDR size of a product."""
    if mphr.get("PRODUCT_TYPE") != "SZF":
        msg = f"{path}: product type {mphr.get('PRODUCT_TYPE')}, expected SZF"
        raise ValueError(msg)
    major = int(mphr["FORMAT_MAJOR_VERSION"])
    if major not in LAYOUTS:
        msg = f"{path}: SZF format major version {major} not supported"
        raise ValueError(msg)
    return major, LAYOUTS[major], MDR_SIZE[major]


def _work(fields):
    work = [f for f in fields if f not in ("time", "orbit_nr")]
    if "time" in fields or "orbit_nr" in fields:
        work.append("_time")
    return work


def _lines_per_mdr(layout):
    """1, or 6 for format 11 (one line per beam in each MDR)."""
    return int(np.prod(layout["beam_number"][2]))


def _convert_all(mdr, work, layout, major, ignore_noise_ool, pool):
    """All work fields, per line (format 11: MDR x beam flattened to lines)."""
    conv = partial(_convert, mdr=mdr, layout=layout, major=major,
                   ignore_noise_ool=ignore_noise_ool)
    out = dict(zip(work, pool.map(conv, work), strict=True))
    if _lines_per_mdr(layout) > 1:
        out = {f: v.reshape(-1, *v.shape[2:]) for f, v in out.items()}
    return out


def _metadata(mphr, major):
    """Metadata as read_eps_l1b (without filename and orbits)."""
    return {
        "spacecraft_id": np.int8(mphr["SPACECRAFT_ID"][-1]),
        "orbit_start": np.uint32(mphr["ORBIT_START"]),
        "state_vector_time": datetime.strptime(  # noqa: DTZ007
            mphr["STATE_VECTOR_TIME"][:-4], "%Y%m%d%H%M%S"),
        "processor_major_version": np.int16(mphr["PROCESSOR_MAJOR_VERSION"]),
        "processor_minor_version": np.int16(mphr["PROCESSOR_MINOR_VERSION"]),
        "format_major_version": np.int16(major),
        "format_minor_version": np.int16(mphr["FORMAT_MINOR_VERSION"]),
    }


def _assemble(out, fields, mphr, major, path):
    """Time / orbit_nr, metadata and the Szf object."""
    meta = _metadata(mphr, major)
    orbit_start = meta["state_vector_time"] - timedelta(seconds=SVT_TO_ORBIT_START_S)
    orbit_end = orbit_start + timedelta(seconds=ORBIT_S)
    if "_time" in out:
        out["time"] = out.pop("_time")
    if "time" in out:
        orbit_nr = (int(meta["orbit_start"])
                    + (out["time"] > np.datetime64(orbit_end, "ms"))).astype(np.int64)
        meta["orbits"] = {}
        for o in np.unique(orbit_nr):
            meta["orbits"][o] = ((orbit_start, orbit_end) if o == meta["orbit_start"]
                                 else (orbit_end,
                                       orbit_end + timedelta(seconds=ORBIT_S)))
        if "orbit_nr" in fields:
            out["orbit_nr"] = orbit_nr
    meta["filename"] = Path(path).name
    meta["sat_id"] = SAT_ID[meta["spacecraft_id"] - 1]
    data = {f: out[f] for f in fields}
    return Szf(data, meta)


BLOCK_LINES = 4096  # MDRs converted per block while the zip is inflated


def _read_pipelined(inflater, path, fields, ignore_noise_ool, threads):
    """
    Convert blocks of MDRs while the rest of the zip member is inflated.

    Returns None (the caller falls back to the whole buffer) unless all records
    after the headers are MDRs of one size without dummy MDRs.
    """
    buf = inflater.buf
    pos = eps.first_mdr(buf, inflater.wait)
    mphr = eps.parse_mphr(buf)
    major, layout, size = _format(mphr, path)
    n, rem = divmod(inflater.size - pos, size)
    if rem or n == 0:
        return None
    dt = mdr_dtype(layout, _needed(fields, layout), size)
    work = _work(fields)
    per = _lines_per_mdr(layout)
    block = max(1, BLOCK_LINES // per)
    out = {}
    with ThreadPoolExecutor(max(1, min(threads, len(work)))) as pool:
        for i0 in range(0, n, block):
            i1 = min(i0 + block, n)
            inflater.wait(pos + i1 * size)
            blk = np.frombuffer(buf, dt, count=i1 - i0, offset=pos + i0 * size)
            res = _convert_all(blk, work, layout, major, ignore_noise_ool, pool)
            for f, v in res.items():
                if f not in out:
                    out[f] = np.empty((n * per, *v.shape[1:]), v.dtype)
                out[f][i0 * per:i1 * per] = v
    inflater.result()  # size / CRC check
    heads = buf[pos + size * np.arange(n, dtype=np.int64)]
    groups = buf[pos + 1 + size * np.arange(n, dtype=np.int64)]
    if (heads != eps.MDR_CLASS).any() or (groups == eps.DUMMY_GROUP).any():
        return None
    return _assemble(out, fields, mphr, major, path)


def read_szf(path, fields=DEFAULT_FIELDS, ignore_noise_ool=False, threads=8):
    """
    Read an ASCAT SZF EPS native file per line.

    Parameters
    ----------
    path : str or pathlib.Path
        .nat, .zip or .gz file, format major version 11, 12 or 13.
    fields : tuple of str, optional
        Output fields: DEFAULT_FIELDS, plus "f_land" (format 12; format 11:
        0 / 1 from the F_LAND bit), "lcr"
        (format 13), "f_usable_user" (f_usable with ignore_noise_ool) and raw
        MDR fields such as "as_des_pass_eps", "degraded_inst_mdr",
        "degraded_proc_mdr".
    ignore_noise_ool : bool, optional
        For "f_usable_user": do not count "noise out of limits" as a red flag
        (default: False).
    threads : int, optional
        Fields are converted in parallel threads (1: serial; default: 8).

    Returns
    -------
    szf : Szf
        Fields per line, node fields (lines, 192), format 11 (lines, 256);
        NaN for fill and out-of-range values of float fields.
    """
    path = Path(path)
    return _read_szf(path, _open(path), tuple(fields), ignore_noise_ool, threads)


def _open(path):
    """ZipInflater of a .zip file, else the content (see eps.load_bytes)."""
    return eps.ZipInflater(path) if path.suffix == ".zip" else eps.load_bytes(path)


def _read_szf(path, src, fields, ignore_noise_ool, threads):
    """read_szf of a file opened with _open."""
    if isinstance(src, eps.ZipInflater):
        res = _read_pipelined(src, path, fields, ignore_noise_ool, threads)
        if res is not None:
            return res
        buf = src.result()  # fallback: whole buffer
    else:
        buf = src
    mphr = eps.parse_mphr(buf)
    major, layout, size = _format(mphr, path)
    offs = eps.mdr_offsets(buf, size)
    mdr = eps.mdr_view(buf, mdr_dtype(layout, _needed(fields, layout), size), offs)
    work = _work(fields)
    with ThreadPoolExecutor(max(1, min(threads, len(work)))) as pool:
        out = _convert_all(mdr, work, layout, major, ignore_noise_ool, pool)
    return _assemble(out, fields, mphr, major, path)


def read_many(paths, fields=DEFAULT_FIELDS, workers=8, ignore_noise_ool=False,
              threads=1):
    """
    Read many SZF files in parallel threads.

    Inflating and the numpy conversions release the GIL, so the files are read
    in `workers` threads. At most `workers` files are read ahead of the
    consumer, which bounds the memory (~200 MB per orbit with the default
    fields).

    Parameters
    ----------
    paths : iterable of str or pathlib.Path
        Files.
    fields : tuple of str, optional
        Output fields (see read_szf).
    workers : int, optional
        Files read at the same time (default: 8).
    ignore_noise_ool : bool, optional
        See read_szf.
    threads : int, optional
        Threads per file for the field conversion (default: 1).

    Yields
    ------
    path, szf : pathlib.Path, Szf
        In input order.
    """
    read = partial(read_szf, fields=fields, ignore_noise_ool=ignore_noise_ool,
                   threads=threads)
    it = iter(Path(p) for p in paths)
    with ThreadPoolExecutor(max(1, workers)) as ex:
        window = deque()
        for p in it:
            window.append((p, ex.submit(read, p)))
            if len(window) >= workers:
                break
        while window:
            p, fut = window.popleft()
            nxt = next(it, None)
            if nxt is not None:
                window.append((nxt, ex.submit(read, nxt)))
            yield p, fut.result()


# generic output of read_eps_l1b: field -> (dtype, fill value, valid range or
# None), in the order read_eps_l1b returns them
_GENERIC = {
    "orbit_nr": ("<i8", -(2**31), None),
    "f_usable_user": (None, None, None),
    "inc": ("<f4", -999999.0, None),
    "azi": ("<f4", -999999.0, None),
    "sig": ("<f4", -999999.0, None),
    "sat_track_azi": ("<f4", -999999.0, None),
    "swath_indicator": ("i1", -128, (0, 1)),
    "f_land": ("<f4", -999999.0, None),
    "f_usable": ("i1", -128, (0, 2)),
    "as_des_pass": ("u1", 255, (0, 1)),
    "time": ("<M8[ms]", np.datetime64(0, "ms"), None),
    "lon": ("<f4", -999999.0, None),
    "lat": ("<f4", -999999.0, None),
    "flagfield": ("<u4", 2**32 - 1, (0, 2**32 - 2)),
    "sat_id": ("<i8", 999999, None),
}
# f_usable_user: dtype and fill value of the ascat flag functions; format 11
# is not read by read_eps_l1b and takes the format 12 values
_USER = {11: ("u1", 63), 12: ("u1", 63), 13: ("i1", 63)}
# flagfield: native byte order, as the generic output of read_eps_l1b delivers
# it for all format versions
_FLAGFIELD = {11: "<u4", 12: "<u4", 13: "<u4"}
_HAS_F_LAND = (11, 12)


def _generic_fields(major, user):
    return [k for k in _GENERIC
            if (k != "f_land" or major in _HAS_F_LAND)
            and (k != "f_usable_user" or user)]


def _to_generic(szf, major, user, to_xarray):
    """Per beam masked structured array (or xarray.Dataset), one obs per node."""
    names = _generic_fields(major, user)
    d = szf.data
    nodes = d["sig"].shape[1]
    ds = OrderedDict()
    for i, beam in enumerate(BEAMS):
        sel = d["beam_number"] == i + 1
        n = int(sel.sum()) * nodes
        cols, masks, fills, types = {}, {}, {}, []
        for k in names:
            typ, fill, rng = _GENERIC[k]
            if k == "f_usable_user":
                typ, fill = _USER[major]
            if k == "flagfield":
                typ = _FLAGFIELD[major]
            if k == "sat_id":
                v = np.full(n, szf.metadata["sat_id"], np.int64)
            else:
                v = d[k][sel]
                v = np.repeat(v, nodes) if v.ndim == 1 else v.reshape(-1)
            v = v.astype(typ, copy=False)
            if np.dtype(typ).kind == "f":
                m = np.isnan(v)
            elif rng is not None:
                m = (v < rng[0]) | (v > rng[1])
            else:
                m = np.zeros(n, bool)
            cols[k], masks[k], fills[k] = v, m, fill
            types.append((k, typ))
        if to_xarray:
            sub = {}
            for k in names:
                v = np.ma.array(cols[k], mask=masks[k])
                if k == "time":
                    v = v.astype("datetime64[ns]")
                sub[k] = (["obs"], v)
            coords = {c: sub.pop(c) for c in ("lon", "lat", "time")}
            ds[beam] = mask_dtype_nans(
                xr.Dataset(sub, coords=coords, attrs=netcdf_attrs(szf.metadata)))
        else:
            dt = np.dtype(types)
            data = np.empty(n, dt)
            mask = np.empty(n, np.ma.make_mask_descr(dt))
            for k in names:
                data[k] = cols[k]
                mask[k] = masks[k]
            ds[beam] = np.ma.array(data, mask=mask,
                                   fill_value=tuple(fills[k] for k in names))
    return ds


def read_eps_l1b_szf(filename, generic=True, to_xarray=False, flag_kwargs=None,
                     return_ptype=False, threads=8):
    """
    Read an ASCAT Level 1b SZF EPS native file, output as read_eps_l1b.

    SZF files of format major version 11, 12 or 13 with ``generic=True`` are
    read with the fast reader (read_szf); everything else (other products and
    format versions, ``generic=False``, flag_kwargs other than
    ignore_noise_ool) is passed on to read_eps_l1b.

    Parameters
    ----------
    filename : str or pathlib.Path
        .nat, .zip or .gz file.
    generic : bool, optional
        Generic field names (default: True).
    to_xarray : bool, optional
        One xarray.Dataset per beam instead of a masked structured array
        (default: False).
    flag_kwargs : dict, optional
        If given, the summary flag "f_usable_user" is added (supported:
        ``{"ignore_noise_ool": bool}``; default: None).
    return_ptype : bool, optional
        Add "product_type" to the metadata (default: False).
    threads : int, optional
        Threads for the field conversion (default: 8).

    Returns
    -------
    data : OrderedDict
        Per beam ("lf-vv" ... "ra-vv"): numpy.ma.MaskedArray or
        xarray.Dataset.
    metadata : dict
        Metadata.
    """
    path = Path(filename)
    flag_kwargs = None if flag_kwargs is None else dict(flag_kwargs)
    supported = generic and (flag_kwargs is None
                             or set(flag_kwargs) <= {"ignore_noise_ool"})
    if supported:
        src = _open(path)
        mphr = _peek_mphr(src)
        supported = (mphr.get("PRODUCT_TYPE") == "SZF"
                     and int(mphr.get("FORMAT_MAJOR_VERSION", -1)) in LAYOUTS)
    if not supported:
        return read_eps_l1b(filename, generic, to_xarray, flag_kwargs=flag_kwargs,
                            return_ptype=return_ptype)
    major = int(mphr["FORMAT_MAJOR_VERSION"])
    user = flag_kwargs is not None
    fields = ["time", "orbit_nr", "beam_number", "sat_track_azi", "swath_indicator",
              "as_des_pass", "sig", "inc", "azi", "lat", "lon", "flagfield",
              "f_usable"]
    if major in _HAS_F_LAND:
        fields.append("f_land")
    if user:
        fields.append("f_usable_user")
    noise = bool(flag_kwargs.get("ignore_noise_ool", False)) if user else False
    szf = _read_szf(path, src, tuple(fields), noise, threads)
    meta = szf.metadata
    if return_ptype:
        meta["product_type"] = "SZF"
    return _to_generic(szf, major, user, to_xarray), meta


def _peek_mphr(src):
    """MPHR of a file opened with _open (waits only for the first record)."""
    if isinstance(src, eps.ZipInflater):
        src.wait(eps.GRH_SIZE)
        src.wait(eps.record_size(src.buf, 0))
        return eps.parse_mphr(src.buf)
    return eps.parse_mphr(src)


class AscatL1bEpsSzfFileFast(AscatL1bEpsFile):
    """
    ASCAT Level 1b EPS native SZF reader with the fast reader.

    The same interface and output as AscatL1bEpsFileGeneric for SZF files
    (read, read_period, merging of several files); see read_eps_l1b_szf.
    """

    def _read(self, filename, generic=True, to_xarray=False, **kwargs):
        """
        Read one ASCAT Level 1b EPS SZF file.

        Parameters
        ----------
        generic : bool, optional
            Generic field names (default: True).
        to_xarray : bool, optional
            Return xarray.Dataset per beam (default: False).
        **kwargs
            flag_kwargs, threads (see read_eps_l1b_szf).

        Returns
        -------
        data : OrderedDict
            Data per beam.
        metadata : dict
            Metadata.
        """
        return read_eps_l1b_szf(filename, generic, to_xarray, return_ptype=True,
                                **kwargs)
