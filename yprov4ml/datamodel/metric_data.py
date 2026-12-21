
import os
from typing import Any, Dict, List
from typing import Optional
import zarr
import netCDF4 as nc

from yprov4ml.datamodel.compressor_type import compressor_to_type
from yprov4ml.utils.time_utils import get_time

ZARR_CHUNK_SIZE = 1000

class MetricInfo:
    __slots__ = ['name', 'is_input_to', 'is_output_to', 'total_metric_values', 'use_compressor', "generation_time", 'epochDataList']
    
    def __init__(self, name: str, is_input_to: str, is_output_to=str, use_compressor : Optional[str] = None) -> None:
        self.name = name
        self.is_input_to = is_input_to
        self.is_output_to = is_output_to
        self.total_metric_values = 0
        self.use_compressor = use_compressor
        self.generation_time = get_time()
        self.epochDataList: Dict[int, List[Any]] = {}

    def add_metric(self, value: Any, epoch: int, timestamp : int) -> None:
        if epoch not in self.epochDataList:
            self.epochDataList[epoch] = []

        self.epochDataList[epoch].append((value, timestamp))
        self.total_metric_values += 1

    def save_to_file(
            self, 
            path: str, 
            file_type: str,
            csv_separator : str = ",", 
            process: Optional[int] = None, 
        ) -> None:

        process = process if process is not None else 0
        file = os.path.join(path, f"{self.name}_{self.is_input_to}_{self.is_output_to}_GR{process}")

        ft = f"{file}.{file_type}"
        if file_type == "zarr":
            self.save_to_zarr(ft)
        elif file_type == "csv":
            self.save_to_txt(ft, csv_separator)
        elif file_type == "nc":
            self.save_to_netCDF(ft)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")

        self.epochDataList = {}

    def save_to_netCDF(self, netcdf_file: str) -> None:

        if os.path.exists(netcdf_file):
            dataset = nc.Dataset(netcdf_file, mode='a', format='NETCDF4')
        else:
            dataset = nc.Dataset(netcdf_file, mode='w', format='NETCDF4')
            dataset._name = self.name
            dataset._is_input_to = str(self.is_input_to)
            dataset._is_output_to = str(self.is_output_to)

            compression = 'zlib' if compressor_to_type(self.use_compressor) else None
            dataset.createDimension('time', None)
            dataset.createVariable('epochs', 'i4', ('time',), compression)
            dataset.createVariable('values', 'f4', ('time',), compression)
            dataset.createVariable('timestamps', 'i8', ('time',), compression)

        epochs = []
        values = []
        timestamps = []

        for epoch, items in self.epochDataList.items():
            for value, timestamp in items:
                epochs.append(epoch)
                values.append(value)
                timestamps.append(timestamp)

        current_size = dataset.dimensions['time'].size
        new_size = current_size + len(epochs)

        dataset.variables['epochs'][current_size:new_size] = epochs
        dataset.variables['values'][current_size:new_size] = values
        dataset.variables['timestamps'][current_size:new_size] = timestamps

        dataset.close()

    def save_to_zarr(self, zarr_file: str) -> None:

        if os.path.exists(zarr_file):
            dataset = zarr.open(zarr_file, mode='a')
        else:
            dataset = zarr.open(zarr_file, mode='w')
            dataset.attrs['name'] = self.name
            dataset.attrs['is_input_to'] = str(self.is_input_to)
            dataset.attrs['is_output_to'] = str(self.is_output_to)

        epochs = []
        values = []
        timestamps = []

        for epoch, items in self.epochDataList.items():
            for value, timestamp in items:
                epochs.append(epoch)
                values.append(value)
                timestamps.append(timestamp)

        compressor = compressor_to_type(self.use_compressor)

        for arr_name, data in (("epochs", epochs), ("values", values), ("timestamps", timestamps)):
            if arr_name not in dataset:
                if hasattr(dataset, "create_array"):
                    # Zarr v3 API
                    kwargs = {}
                    if compressor is not None:
                        kwargs["compressors"] = [compressor]
                    dataset.create_array(
                        arr_name, shape=(0,), chunks=(ZARR_CHUNK_SIZE,),
                        dtype='i8' if arr_name == "timestamps" else ('f4' if arr_name == "values" else 'i4'),
                        overwrite=True, **kwargs,
                    )
                else:
                    # Zarr v2 API
                    dataset.create_dataset(
                        arr_name, shape=(0,), chunks=(ZARR_CHUNK_SIZE,),
                        dtype='i8' if arr_name == "timestamps" else ('f4' if arr_name == "values" else 'i4'),
                        overwrite=True, compressor=compressor,
                    )

            arr = dataset[arr_name]
            if hasattr(arr, "append"):
                arr.append(data)
            else:
                # Zarr v3 has no Array.append; resize and assign instead
                n = len(data)
                old = arr.shape[0]
                arr.resize((old + n,))
                arr[old:old + n] = data

        dataset.store.close()

        # consolidate metadata so xarray/zarr readers (e.g. xr.open_zarr) work
        consolidate = getattr(zarr, "consolidate_metadata", None)
        if consolidate is not None:
            try:
                consolidate(zarr_file)
            except Exception:
                pass

    def save_to_txt(self, txt_file: str,  csv_separator : str = ",") -> None:
        file_exists = os.path.exists(txt_file)
    
        with open(txt_file, "a") as f:
            if not file_exists:
                f.write(f"epoch{csv_separator}value{csv_separator}timestep\n")
            
            lines = []
            for epoch, values in self.epochDataList.items():
                for value, timestamp in values:
                    lines.append(f"{epoch}{csv_separator}{value}{csv_separator}{timestamp}")
            f.write("\n".join(lines) + "\n")
