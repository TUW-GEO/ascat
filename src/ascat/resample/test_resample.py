
from pathlib import Path

from ascat.regrid.interface import swath_regrid_main
from ascat.resample.interface import swath_resample_main

def test_single():

    filename = "/data-write/USERS/shahn/ascat_test_data/W_IT-HSAF-ROME,SAT,SSM-ASCAT-METOPC-12.5km-H121_C_LIIB_20241022071120_20240601140000_20240601145959____.nc"
    outpath = "/data-write/USERS/shahn/ascat_test_data_output/"
    cli_args = [
        filename,
        outpath,
        "0.1",
        "--grid_store",
        "/home/shahn/Downloads",
        "--neighbours", "50",
        "--radius", "25000",
    ]
    swath_resample_main(cli_args)

    # cli_args = [
    #     filename,
    #     outpath,
    #     "0.1",
    #     "--suffix", "regrid"
    # ]
    # swath_regrid_main(cli_args)


def process_test_data():

    in_path = Path("/data-write/RADAR/hsaf/h121_v2.0/netcdf/metop_b/2024/06/")
    nc_files = list(in_path.glob("*.nc"))
    out_path = "/data-write/USERS/shahn/ascat_cgls_test_data/"

    for filename in nc_files:
        cli_args = [
            str(filename),
            out_path,
            "0.1",
        ]
        swath_resample_main(cli_args)


if __name__ == '__main__':
    test_single()
    # process_test_data()
