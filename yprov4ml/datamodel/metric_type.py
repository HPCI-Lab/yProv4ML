def get_file_type(metrics_file_type: str) -> str:
    if metrics_file_type in ("csv", "txt"):
        return ".csv"
    elif metrics_file_type in ("nc", "netcdf"):
        return ".nc"
    elif metrics_file_type == "zarr":
        return ".zarr"
    else:
        raise NotImplementedError()
