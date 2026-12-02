# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 TU Wien
# SPDX-FileContributor: For a full list of authors, see the AUTHORS file.

"""
Test the fast EPS native SZF reader against read_eps_l1b.

The format 12 file is part of the test data. A format 13 file (e.g. the
EUMETSAT reprocessed Metop-A release) is not; set ASCAT_SZF_FMV13_FILE to the
path of one (.nat or .zip) to run the format 13 tests. Format 11, which
read_eps_l1b does not read, is tested against the MDRs decoded with the XML
template (read_eps) if ASCAT_SZF_FMV11_FILE is set to a .nat file.
"""

import gzip
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from ascat.read_native.eps_native import (
    AscatL1bEpsFileGeneric,
    read_eps,
    read_eps_l1b,
)
from ascat.read_native.eps_szf_fast import (
    AscatL1bEpsSzfFileFast,
    NODES,
    read_eps_l1b_szf,
    read_many,
    read_szf,
)

from get_path import get_testdata_path

pytestmark = pytest.mark.skipif(sys.platform == "win32",
                                reason="Does not work on Windows")

EPS_DIR = get_testdata_path() / "eumetsat" / "ASCAT_generic_reader_data" / "eps_nat"
FMV12 = EPS_DIR / (
    "ASCA_SZF_1B_M01_20180611041800Z_20180611055959Z_N_O_20180611050637Z.nat")
SZR = EPS_DIR / (
    "ASCA_SZR_1B_M02_20100609013900Z_20100609032058Z_R_O_20130824233100Z.nat")
FMV13 = os.environ.get("ASCAT_SZF_FMV13_FILE")
FMV11 = os.environ.get("ASCAT_SZF_FMV11_FILE")

FILES = [FMV12] + ([Path(FMV13)] if FMV13 else [])
needs13 = pytest.mark.skipif(FMV13 is None, reason="ASCAT_SZF_FMV13_FILE not set")
needs11 = pytest.mark.skipif(FMV11 is None, reason="ASCAT_SZF_FMV11_FILE not set")


def assert_same_beam(a, b, beam):
    """Same dtype, fill values, masks and filled data (masked arrays)."""
    assert a.dtype == b.dtype, beam
    assert a.shape == b.shape, beam
    for k in a.dtype.names:
        np.testing.assert_array_equal(np.ma.getmaskarray(a[k]),
                                      np.ma.getmaskarray(b[k]),
                                      err_msg=f"{beam} {k} mask")
        assert a[k].fill_value == b[k].fill_value, f"{beam} {k} fill value"
        np.testing.assert_array_equal(np.ma.filled(a[k]), np.ma.filled(b[k]),
                                      err_msg=f"{beam} {k}")


def assert_same_metadata(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == b[k], k
        assert type(a[k]) is type(b[k]), k


def nat_of(path, tmp_path):
    if path.suffix != ".zip":
        return path
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".nat"))
        return Path(zf.extract(name, tmp_path))


@pytest.fixture(params=FILES, ids=lambda p: p.name[:20])
def path(request):
    return request.param


@pytest.mark.parametrize("flag_kwargs", [None, {"ignore_noise_ool": True}])
def test_generic_matches_read_eps_l1b(path, flag_kwargs):
    ours, m_ours = read_eps_l1b_szf(path, flag_kwargs=flag_kwargs)
    ref, m_ref = read_eps_l1b(path, generic=True, flag_kwargs=flag_kwargs)
    assert list(ours) == list(ref)
    for beam in ref:
        assert_same_beam(ours[beam], ref[beam], beam)
    assert_same_metadata(m_ours, m_ref)


def test_xarray_matches_read_eps_l1b(path):
    ours, _ = read_eps_l1b_szf(path, to_xarray=True)
    ref, _ = read_eps_l1b(path, generic=True, to_xarray=True)
    for beam in ref:
        xr.testing.assert_identical(ours[beam], ref[beam])


def test_zip_equals_nat(tmp_path):
    z = tmp_path / (FMV12.stem + ".zip")
    with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(FMV12, FMV12.name)
    a, ma = read_eps_l1b_szf(FMV12)
    b, mb = read_eps_l1b_szf(z)
    for beam in a:
        assert_same_beam(a[beam], b[beam], beam)
    ma.pop("filename")
    mb.pop("filename")
    assert_same_metadata(ma, mb)


def test_compressed_file_inflated_once(tmp_path, monkeypatch):
    from ascat.read_native import eps_records

    z = tmp_path / (FMV12.stem + ".zip")
    with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(FMV12, FMV12.name)
    gz = tmp_path / (FMV12.name + ".gz")
    gz.write_bytes(gzip.compress(FMV12.read_bytes()))
    calls = []

    class ZipInflater(eps_records.ZipInflater):
        def __init__(self, *args, **kwargs):
            calls.append("ZipInflater")
            super().__init__(*args, **kwargs)

    load_bytes = eps_records.load_bytes
    monkeypatch.setattr(eps_records, "ZipInflater", ZipInflater)
    monkeypatch.setattr(eps_records, "load_bytes",
                        lambda p: calls.append("load_bytes") or load_bytes(p))
    read_eps_l1b_szf(z)
    read_eps_l1b_szf(gz)
    assert calls == ["ZipInflater", "load_bytes"]


def test_per_line_reader(path, tmp_path):
    s = read_szf(path)
    assert s["sig"].shape == (len(s["time"]), NODES)
    ref, _ = read_eps_l1b(nat_of(path, tmp_path), generic=True)
    lf = s.beam("lf-vv")
    np.testing.assert_array_equal(
        lf["sig"].ravel(), np.ma.filled(ref["lf-vv"]["sig"].astype(np.float32),
                                        np.nan))
    np.testing.assert_array_equal(np.repeat(lf["time"], NODES),
                                  np.ma.getdata(ref["lf-vv"]["time"]))
    # threads do not change the result
    s1 = read_szf(path, threads=1)
    for k in s.data:
        np.testing.assert_array_equal(s[k], s1[k], err_msg=k)


def test_read_many_in_order():
    paths = [FMV12, FMV12]
    out = list(read_many(paths, workers=2))
    assert [p for p, _ in out] == paths
    np.testing.assert_array_equal(out[0][1]["sig"], out[1][1]["sig"])


def test_fallback_to_read_eps_l1b():
    # other product type
    a, _ = read_eps_l1b_szf(SZR)
    b, _ = read_eps_l1b(SZR, generic=True)
    np.testing.assert_array_equal(a, b)
    # original field names
    a, _ = read_eps_l1b_szf(FMV12, generic=False)
    b, _ = read_eps_l1b(FMV12, generic=False)
    for beam in b:
        np.testing.assert_array_equal(a[beam], b[beam])


def test_file_class_matches_generic_class():
    a, ma = AscatL1bEpsSzfFileFast(FMV12).read()
    b, mb = AscatL1bEpsFileGeneric(FMV12).read()
    for beam in b:
        assert_same_beam(a[beam], b[beam], beam)
    assert_same_metadata(ma, mb)
    # several files are merged per beam, keeping masks and fill values
    for cls, one in [(AscatL1bEpsSzfFileFast, a), (AscatL1bEpsFileGeneric, b)]:
        two, _ = cls([FMV12, FMV12]).read()
        for beam in one:
            x = one[beam]
            assert np.ma.getmaskarray(x["sig"]).any()
            for k in x.dtype.names:
                np.testing.assert_array_equal(
                    np.ma.getmaskarray(two[beam][k]),
                    np.tile(np.ma.getmaskarray(x[k]), 2), err_msg=f"{beam} {k}")
                assert two[beam][k].fill_value == x[k].fill_value, f"{beam} {k}"


@needs13
def test_fmv13_lcr():
    s = read_szf(FMV13, fields=("lcr", "beam_number"))
    assert s["lcr"].shape[1] == NODES
    with pytest.raises(KeyError):
        read_szf(FMV13, fields=("f_land",))


@pytest.fixture(scope="module")
def fmv11():
    """Fast reader output and the MDRs decoded with the XML template."""
    fields = ("time", "beam_number", "swath_indicator", "as_des_pass", "sig",
              "inc", "azi", "lat", "lon", "flagfield", "f_usable", "f_land")
    raw = read_eps(FMV11, full=True, scale_mdr=False).mdr
    return read_szf(FMV11, fields=fields), raw


def bits(a, *pos):
    """OR of the given bits of a, each moved to bit 0."""
    return np.bitwise_or.reduce([(a.astype(np.uint32) >> p) & 1 for p in pos])


@needs11
def test_fmv11_matches_template(fmv11):
    s, raw = fmv11
    n = raw.size * 6  # six beams per MDR
    assert s["sig"].shape == (n, 256)
    for f, name, lim in [("sig", "SIGMA0_FULL", 50), ("inc", "INC_ANGLE_FULL", 90),
                         ("lat", "LATITUDE_FULL", 90)]:
        r = raw[name].reshape(n, 256)
        ref = (r / 1e6).astype(np.float32)
        ref[(r == -(2**31)) | (np.abs(ref) > lim)] = np.nan
        np.testing.assert_array_equal(s[f], ref, err_msg=f)
    lon = s["lon"][~np.isnan(s["lon"])]
    assert lon.min() >= -180  # noqa: PLR2004
    assert lon.max() <= 180  # noqa: PLR2004
    utc = raw["UTC_LOCALISATION"].reshape(n)
    np.testing.assert_array_equal(
        s["time"], np.datetime64("2000-01-01", "ms")
        + utc["day"].astype("timedelta64[D]") + utc["ms"].astype("timedelta64[ms]"))
    np.testing.assert_array_equal(s["beam_number"], raw["BEAM_NUMBER"].reshape(n))
    # sat_track_azi < 270 (scaled by 10^2, as format 12), which is the inverse
    # of the file's pass flag except at the turning points, as in format 12
    sta = raw["SAT_TRACK_AZI"].reshape(n) / 100
    np.testing.assert_array_equal(s["as_des_pass"], sta < 270)  # noqa: PLR2004
    agree = s["as_des_pass"] == 1 - raw["AS_DES_PASS"].reshape(n)
    assert agree.mean() > 0.999  # noqa: PLR2004


@needs11
def test_fmv11_flags(fmv11):
    s, raw = fmv11
    n = raw.size * 6
    line = {k: raw[f"FLAGFIELD_{k}"].reshape(n)[:, None]
            for k in ("SIN", "RF", "PL", "GEN1")}
    gen2 = raw["FLAGFIELD_GEN2"].reshape(n, 256)
    amber = bits(line["SIN"], 4) | bits(line["RF"], 0, 3) | bits(gen2, 0)
    red = bits(line["RF"], 1, 4) | bits(line["PL"], 0, 1, 2, 3) | bits(line["GEN1"], 1)
    np.testing.assert_array_equal(
        s["f_usable"], np.broadcast_to(np.where(red, 2, amber), (n, 256)))
    np.testing.assert_array_equal(s["f_land"], bits(gen2, 1).astype(np.float32))
    np.testing.assert_array_equal(s["flagfield"] >> 16 & 1, bits(gen2, 1))


@needs11
def test_fmv11_generic_and_zip(fmv11, tmp_path):
    s, _ = fmv11
    data, meta = read_eps_l1b_szf(FMV11)
    assert meta["format_major_version"] == 11  # noqa: PLR2004
    lf = data["lf-vv"]
    assert "f_land" in lf.dtype.names
    sel = s["beam_number"] == 1
    np.testing.assert_array_equal(np.ma.getmaskarray(lf["sig"]),
                                  np.isnan(s["sig"][sel]).ravel())
    src = Path(FMV11)
    z = tmp_path / (src.stem + ".zip")
    with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(src, src.name)
    sz = read_szf(z, fields=tuple(s.data))
    for k in s.data:
        np.testing.assert_array_equal(s[k], sz[k], err_msg=k)
