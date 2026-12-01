# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 TU Wien
# SPDX-FileContributor: For a full list of authors, see the AUTHORS file.

"""
Test the fast EPS native SZF reader against read_eps_l1b.

The format 12 file is part of the test data. A format 13 file (e.g. the
EUMETSAT reprocessed Metop-A release) is not; set ASCAT_SZF_FMV13_FILE to the
path of one (.nat or .zip) to run the format 13 tests.
"""

import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from ascat.read_native.eps_native import AscatL1bEpsFileGeneric, read_eps_l1b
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

FILES = [FMV12] + ([Path(FMV13)] if FMV13 else [])
needs13 = pytest.mark.skipif(FMV13 is None, reason="ASCAT_SZF_FMV13_FILE not set")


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
    # several files are merged per beam
    a2, _ = AscatL1bEpsSzfFileFast([FMV12, FMV12]).read()
    assert a2["lf-vv"].size == 2 * a["lf-vv"].size


@needs13
def test_fmv13_lcr():
    s = read_szf(FMV13, fields=("lcr", "beam_number"))
    assert s["lcr"].shape[1] == NODES
    with pytest.raises(KeyError):
        read_szf(FMV13, fields=("f_land",))
