import os

import pytest
import xarray as xr

from yprov4ml.datamodel.artifact_data import ArtifactInfo
from yprov4ml.datamodel.attribute_type import (
    KIND_EXECUTION_TIME,
    KIND_FLOPS_PER_BATCH,
    KIND_FLOPS_PER_EPOCH,
    KIND_METRIC,
    KIND_MODEL_VERSION,
    KIND_PARAMETER,
    KIND_SYSTEM_METRIC,
    get_source_from_kind,
)
from yprov4ml.datamodel.compressor_type import (
    COMPRESSOR_BLOSC_ZSTD,
    COMPRESSOR_LZ4,
    COMPRESSOR_NONE,
    COMPRESSOR_ZIP,
    COMPRESSORS_FOR_ZARR,
    compressor_to_type,
)
from yprov4ml.datamodel.metric_data import MetricInfo
from yprov4ml.datamodel.metric_type import get_file_type


class TestMetricInfo:
    def _filled(self, **kwargs):
        m = MetricInfo("acc", is_input_to="data", is_output_to="Training", **kwargs)
        m.add_metric(0.5, epoch=0, timestamp=1000)
        m.add_metric(0.7, epoch=1, timestamp=2000)
        m.add_metric(0.9, epoch=1, timestamp=3000)
        return m

    def test_csv_save(self, tmp_path):
        m = self._filled()
        m.save_to_file(str(tmp_path), file_type="csv")
        expected = tmp_path / "acc_data_Training_GR0.csv"
        assert expected.exists()
        content = expected.read_text()
        assert "epoch,value,timestep" in content.splitlines()[0]
        assert content.count("\n") >= 3

    def test_csv_custom_separator(self, tmp_path):
        m = self._filled()
        m.save_to_file(str(tmp_path), file_type="csv", csv_separator=";")
        content = (tmp_path / "acc_data_Training_GR0.csv").read_text()
        assert content.splitlines()[0] == "epoch;value;timestep"

    def test_netcdf_save_and_read(self, tmp_path):
        m = self._filled()
        m.save_to_file(str(tmp_path), file_type="nc")
        path = tmp_path / "acc_data_Training_GR0.nc"
        assert path.exists()
        ds = xr.open_dataset(path)
        assert ds["values"].shape[0] == 3
        assert sorted(ds["epochs"].values.tolist()) == [0, 1, 1]
        ds.close()

    def test_zarr_save_and_read(self, tmp_path):
        import zarr
        m = self._filled(use_compressor=COMPRESSOR_NONE)
        m.save_to_file(str(tmp_path), file_type="zarr")
        path = tmp_path / "acc_data_Training_GR0.zarr"
        assert path.exists()
        g = zarr.open(str(path), mode="r")
        assert g["values"].shape[0] == 3
        assert sorted(g["epochs"][:].tolist()) == [0, 1, 1]

    def test_zarr_save_with_compressor(self, tmp_path):
        import zarr
        m = self._filled(use_compressor=COMPRESSOR_BLOSC_ZSTD)
        m.save_to_file(str(tmp_path), file_type="zarr")
        g = zarr.open(str(tmp_path / "acc_data_Training_GR0.zarr"), mode="r")
        assert g["values"].shape[0] == 3

    def test_zarr_append_across_saves(self, tmp_path):
        import zarr
        m = self._filled(use_compressor=COMPRESSOR_NONE)
        m.save_to_file(str(tmp_path), file_type="zarr")
        # simulate save_after_n_logs periodic flush: add more and save again
        m.add_metric(0.95, epoch=2, timestamp=4000)
        m.save_to_file(str(tmp_path), file_type="zarr")
        g = zarr.open(str(tmp_path / "acc_data_Training_GR0.zarr"), mode="r")
        assert g["values"].shape[0] == 4

    def test_unsupported_file_type(self, tmp_path):
        m = self._filled()
        with pytest.raises(ValueError, match="Unsupported file type"):
            m.save_to_file(str(tmp_path), file_type="json")

    def test_epoch_grouping(self):
        m = MetricInfo("m", is_input_to=None, is_output_to=None)
        m.add_metric(1.0, epoch=0, timestamp=1)
        m.add_metric(2.0, epoch=0, timestamp=2)
        m.add_metric(3.0, epoch=5, timestamp=3)
        assert m.total_metric_values == 3
        assert len(m.epochDataList[0]) == 2
        assert len(m.epochDataList[5]) == 1


class TestArtifactInfo:
    def test_fields(self):
        a = ArtifactInfo("model", "/tmp/model.pt", step=3, is_input_to="in", is_output_to="out", is_model=True)
        assert a.path == "model"
        assert a.value == "/tmp/model.pt"
        assert a.step == 3
        assert a.is_model_version is True
        assert a.is_input_to == "in"
        assert a.is_output_to == "out"


class TestCompressors:
    def test_constants(self):
        assert COMPRESSOR_NONE == "none"
        assert COMPRESSOR_ZIP == "zip"
        assert COMPRESSOR_BLOSC_ZSTD == "blosc_zstd"
        assert COMPRESSOR_LZ4 == "l4"
        assert set(COMPRESSORS_FOR_ZARR) == {COMPRESSOR_BLOSC_ZSTD, COMPRESSOR_LZ4}

    def test_compressor_to_type(self):
        assert compressor_to_type(COMPRESSOR_NONE) is None
        assert compressor_to_type(None) is None
        assert compressor_to_type(False) is None
        assert compressor_to_type(True) == "zip"
        assert compressor_to_type(COMPRESSOR_ZIP) == "zip"
        assert compressor_to_type(COMPRESSOR_BLOSC_ZSTD) is not None
        assert compressor_to_type(COMPRESSOR_LZ4) is not None
        with pytest.raises(AttributeError):
            compressor_to_type("bogus")


class TestGetSourceFromKind:
    def test_sources(self):
        assert KIND_METRIC == 'metric'
        assert get_source_from_kind(KIND_METRIC) == "custom_metric"
        assert get_source_from_kind(KIND_FLOPS_PER_BATCH) == "fvcore.nn.FlopCountAnalysis"
        assert get_source_from_kind(KIND_FLOPS_PER_EPOCH) == "fvcore.nn.FlopCountAnalysis"
        assert get_source_from_kind(KIND_SYSTEM_METRIC) in {"pyamdgpuinfo", "apple_gpu"}
        assert get_source_from_kind(KIND_EXECUTION_TIME) == "std.time"
        assert get_source_from_kind(KIND_MODEL_VERSION) == "torch"
        assert get_source_from_kind(KIND_PARAMETER) == ""
        assert get_source_from_kind(None) == "custom_metric"
        assert get_source_from_kind("bogus") == ""


class TestGetFileType:
    def test_extensions(self):
        assert get_file_type("csv") == ".csv"
        assert get_file_type("txt") == ".csv"
        assert get_file_type("nc") == ".nc"
        assert get_file_type("netcdf") == ".nc"
        assert get_file_type("zarr") == ".zarr"
        with pytest.raises(NotImplementedError):
            get_file_type("bogus")
