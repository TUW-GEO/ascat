# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 TU Wien
# SPDX-FileContributor: For a full list of authors, see the AUTHORS file.

"""
Readers for ASCAT Level 1b in HDF5 format.
"""

import os
from collections import defaultdict
from collections import OrderedDict
from contextlib import contextmanager

import h5py
import numpy as np
import xarray as xr

from ascat.utils import mask_dtype_nans
from ascat.utils import hstack
from ascat.utils import netcdf_attrs
from ascat.utils import tmp_unzip
from ascat.read_native import AscatFile
from ascat.read_native.eps_native import set_flags

@contextmanager
def _open_h5(filename):
    """Open an HDF5 file, from an unzipped temporary copy if .gz or .zip."""
    zipped = os.path.splitext(filename)[1] in (".gz", ".zip")
    path = tmp_unzip(filename) if zipped else filename
    try:
        with h5py.File(path, mode="r") as fid:
            yield fid
    finally:
        if zipped:
            os.remove(path)


class AscatL1bHdf5File(AscatFile):
    """
    Class reading ASCAT Level 1b file in HDF5 format.
    """

    def _read(self, filename, generic=True, to_xarray=False):
        """
        Read one ASCAT Level 1b HDF5 file.

        Parameters
        ----------
        generic : bool, optional
            "True" reading and converting into generic format or
            "False" reading original field names (default: False).
        to_xarray : bool, optional
            "True" return data as xarray.Dataset
            "False" return data as numpy.ndarray (default: False).

        Returns
        -------
        ds : dict
            ASCAT data.
        metadata : dict
            Metadata.
        """
        data = {}
        metadata = {}

        root = "U-MARF/EPS/ASCA_SZF_1B/"
        mdr_path = root + "DATA/MDR_1B_FULL_ASCA_Level_1_ARRAY_000001"
        mdr_descr_path = root + "DATA/MDR_1B_FULL_ASCA_Level_1_DESCR"
        metadata_path = root + "METADATA"

        with _open_h5(filename) as fid:
            mdr = fid[mdr_path]
            mdr_descr = fid[mdr_descr_path]
            mdr_metadata = fid[metadata_path]
            var_names = list(mdr.dtype.names)

            for var_name in var_names:
                data[var_name.lower()] = mdr[var_name]

                if var_name.encode() in mdr_descr["EntryName"]:
                    pos = mdr_descr["EntryName"] == var_name.encode()
                    scale = mdr_descr["Scale Factor"][pos][0].decode()

                    if scale != "n/a":
                        data[var_name.lower()] = (data[
                            var_name.lower()] / (10. ** float(scale))).astype(
                                np.float32)

            fields = ["SPACECRAFT_ID", "ORBIT_START",
                      "PROCESSOR_MAJOR_VERSION", "PROCESSOR_MINOR_VERSION",
                      "FORMAT_MAJOR_VERSION", "FORMAT_MINOR_VERSION"]

            for f in fields:
                pos = np.char.startswith(
                    mdr_metadata["MPHR/MPHR_TABLE"]["EntryName"], f.encode())
                var = mdr_metadata["MPHR/MPHR_TABLE"]["EntryValue"][
                    pos][0].decode()

                if f == "SPACECRAFT_ID":
                    var = var[-1]

                metadata[f.lower()] = int(var)

        # modify longitudes [0, 360] to [-180, 180]
        mask = data["longitude_full"] > 180
        data["longitude_full"][mask] += -360.

        data["time"] = np.datetime64("2000-01-01") + data[
            "utc_localisation-days"].astype("timedelta64[D]") + data[
                "utc_localisation-milliseconds"].astype("timedelta64[ms]")

        # modify azimuth angles to [0, 360]
        if "azi_angle_full" in var_names:
            mask = data["azi_angle_full"] < 0
            data["azi_angle_full"][mask] += 360

        rename_coords = {"longitude_full": ("lon", np.float32),
                         "latitude_full": ("lat", np.float32)}

        for var_name, (new_name, new_dtype) in rename_coords.items():
            data[new_name] = data.pop(var_name).astype(new_dtype)

        if generic:
            data = conv_hdf5l1b_generic(data, metadata)

        # 1 Left Fore Antenna, 2 Left Mid Antenna 3 Left Aft Antenna
        # 4 Right Fore Antenna, 5 Right Mid Antenna, 6 Right Aft Antenna
        left_beams = ["lf-vv", "lm-vv", "la-vv"]
        right_beams = ["rf-vv", "rm-vv", "ra-vv"]

        all_beams = left_beams + right_beams

        ds = OrderedDict()

        for i, beam in enumerate(all_beams):

            subset = data["beam_number"] == i+1
            metadata["beam_number"] = i+1
            metadata["beam_name"] = beam

            # convert dict to xarray.Dataset or numpy.ndarray
            if to_xarray:
                sub_data = {}
                for var_name in data.keys():

                    if var_name == "beam_number" and generic:
                        continue

                    if len(data[var_name].shape) == 1:
                        dim = ["obs"]
                    elif len(data[var_name].shape) == 2:
                        dim = ["obs", "echo"]

                    sub_data[var_name] = (dim, data[var_name][subset])

                coords = {}
                # Without the generic conversion the coordinates keep the
                # names they have in the file.
                coords_fields = ["lon", "longitude", "longitude_full",
                                 "lat", "latitude", "latitude_full", "time"]

                for cf in coords_fields:
                    if cf in sub_data:
                        coords[cf] = sub_data.pop(cf)

                ds[beam] = xr.Dataset(sub_data, coords=coords,
                                      attrs=netcdf_attrs(metadata))
                if generic:
                    ds[beam] = mask_dtype_nans(ds[beam])
            else:
                # collect dtype info
                dtype = []
                for var_name in data.keys():

                    if var_name == "beam_number" and generic:
                        continue

                    if len(data[var_name][subset].shape) == 1:
                        dtype.append(
                            (var_name, data[var_name][subset].dtype.str))
                    elif len(data[var_name][subset].shape) > 1:
                        dtype.append((var_name, data[var_name][
                            subset].dtype.str, data[var_name][
                                subset].shape[1:]))

                ds[beam] = np.empty(
                    data["time"][subset].size, dtype=np.dtype(dtype))

                for var_name in data.keys():
                    if var_name == "beam_number" and generic:
                        continue
                    ds[beam][var_name] = data[var_name][subset]

        return ds, metadata

    def _merge(self, data):
        """
        Merge data.

        Parameters
        ----------
        data : list
            List of array.

        Returns
        -------
        data : numpy.ndarray
            Data.
        """
        left_beams = ["lf-vv", "lm-vv", "la-vv"]
        right_beams = ["rf-vv", "rm-vv", "ra-vv"]
        all_beams = left_beams + right_beams

        metadata = {}

        if isinstance(data[0], tuple):
            data, metadata = zip(*data)
        merged_data = defaultdict(list)
        for beam in all_beams:
            for d in data:
                merged_data[beam].append(d.pop(beam))
            if isinstance(merged_data[beam][0], xr.Dataset):
                merged_data[beam] = xr.concat(merged_data[beam],
                                              dim="obs",
                                              combine_attrs="drop_conflicts")
            else:
                merged_data[beam] = hstack(merged_data[beam])

        merged_data = (merged_data, metadata)

        return merged_data

class AscatL1bHdf5FileGeneric(AscatL1bHdf5File):
    """
    The same as AscatL1bHdf5File but with generic=True by default.
    """
    def _read(self, filename, generic=True, to_xarray=False, **kwargs):
        return super()._read(filename, generic=generic, to_xarray=to_xarray, **kwargs)


def conv_hdf5l1b_generic(data, metadata):
    """
    Rename and convert data types of dataset.

    Parameters
    ----------
    data : dict of numpy.ndarray
        Original dataset.
    metadata : dict
        Metadata.

    Returns
    -------
    data : dict of numpy.ndarray
        Converted dataset.
    """
    # convert spacecraft_id to internal sat_id
    sat_id = np.array([4, 3, 5])
    metadata["sat_id"] = sat_id[metadata["spacecraft_id"]-1]

    # compute ascending/descending direction
    data["as_des_pass"] = (
        data["sat_track_azi"] < 270).astype(np.uint8)

    flags = {"flagfield_rf1": np.repeat(data["flagfield_rf1"], 192),
             "flagfield_rf2": np.repeat(data["flagfield_rf2"], 192),
             "flagfield_pl": np.repeat(data["flagfield_pl"], 192),
             "flagfield_gen1": data["flagfield_gen1"].flatten(),
             "flagfield_gen2": data["flagfield_gen2"].flatten()}

    data["f_usable"] = set_flags(flags)
    data["f_usable"] = data["f_usable"].reshape(-1, 192)

    data["swath_indicator"] = np.int8(data["beam_number"].flatten() > 3)

    skip_fields = ["utc_localisation-days", "utc_localisation-milliseconds",
                   "degraded_inst_mdr", "degraded_proc_mdr", "flagfield_rf1",
                   "flagfield_rf2", "flagfield_pl", "flagfield_gen1",
                   "flagfield_gen2"]

    gen_fields_lut = {"inc_angle_full": ("inc", np.float32),
                      "azi_angle_full": ("azi", np.float32),
                      "sigma0_full": ("sig", np.float32),
                      "land_frac": ("f_land", np.float32)}

    for var_name in skip_fields:
        if var_name in data:
            data.pop(var_name)

    num_cells = data["lat"].shape[1]

    # list() because the loop renames, and so changes, the dictionary
    for var_name in list(data.keys()):
        if len(data[var_name].shape) == 1:
            data[var_name] = np.repeat(data[var_name], num_cells)
        if len(data[var_name].shape) == 2:
            data[var_name] = data[var_name].flatten()

        if var_name in gen_fields_lut:
            new_name, new_dtype = gen_fields_lut[var_name]
            data[new_name] = data.pop(var_name).astype(new_dtype)

    data["sat_id"] = np.repeat(metadata["sat_id"], data["time"].size)

    return data
