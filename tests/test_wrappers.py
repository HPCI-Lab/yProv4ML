import os

import pytest
import torch
import torch.nn as nn

import yprov4ml
from yprov4ml.constants import PROV4ML_DATA
from yprov4ml.wrappers.indexed_dataset import IndexedDatasetWrapper
from yprov4ml.wrappers.tracked_function import ProvenanceTrackedFunction
from yprov4ml.wrappers.tracked_layers import WeightDistributionTrackedModel
from yprov4ml.wrappers.tracked_model import ProvenanceTrackedModel


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class TestProvenanceTrackedFunction:
    def test_logs_metric_and_returns_result(self, prov_run):
        loss_fn = nn.MSELoss()
        tracked = ProvenanceTrackedFunction(loss_fn, is_input_to="Training", is_output_to="log")
        pred = torch.randn(4, 2)
        target = torch.randn(4, 2)
        result = tracked(pred, target)

        assert isinstance(result, torch.Tensor)
        assert ("MSELoss", "log") in PROV4ML_DATA.metrics
        assert PROV4ML_DATA.metrics[("MSELoss", "log")].total_metric_values == 1

        # step counter increments
        tracked(pred, target)
        assert PROV4ML_DATA.metrics[("MSELoss", "log")].total_metric_values == 2

    def test_non_tensor_result(self, prov_run):
        def fn(a, b):
            return a + b

        tracked = ProvenanceTrackedFunction(fn)
        assert tracked(1, 2) == 3
        assert ("function", None) in PROV4ML_DATA.metrics or any(
            k[0] == "function" for k in PROV4ML_DATA.metrics
        )

    def test_default_context_is_type_name(self, prov_run):
        tracked = ProvenanceTrackedFunction(nn.MSELoss())
        tracked(torch.tensor(1.0), torch.tensor(2.0))
        assert any(k[0] == "MSELoss" for k in PROV4ML_DATA.metrics)


class TestProvenanceTrackedModel:
    def test_forward_and_close(self, prov_run, monkeypatch):
        monkeypatch.chdir(prov_run)
        model = TinyModel()
        tracked = ProvenanceTrackedModel("tiny", model, context="Training")

        out = tracked(torch.randn(2, 4))
        assert out.shape == (2, 2)

        tracked.close()
        # zarr buffer dir removed after close
        assert not os.path.exists("tiny.zarr")
        # artifact recorded
        assert any(k[0] == "tiny" for k in PROV4ML_DATA.artifacts)

    def test_close_is_idempotent(self, prov_run, monkeypatch):
        monkeypatch.chdir(prov_run)
        tracked = ProvenanceTrackedModel("tiny2", TinyModel())
        tracked(torch.randn(2, 4))
        tracked.close()
        tracked.close()  # must not raise

    def test_hooks_only_on_supported_layers(self, prov_run, monkeypatch):
        monkeypatch.chdir(prov_run)
        model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
        tracked = ProvenanceTrackedModel("seq", model)
        assert len(tracked.handles) == 2
        tracked.close()


class TestWeightDistributionTrackedModel:
    def test_collects_weight_layers(self, prov_run, monkeypatch):
        monkeypatch.chdir(prov_run)
        tracked = WeightDistributionTrackedModel("wd", TinyModel(), is_output_to="Training")
        names = set(tracked._tracked_layers.keys())
        assert "fc1" in names and "fc2" in names
        tracked.close()

    def test_log_epoch_and_close(self, prov_run, monkeypatch):
        monkeypatch.chdir(prov_run)
        tracked = WeightDistributionTrackedModel("wd2", TinyModel(), is_output_to="Training")
        tracked(torch.randn(2, 4))
        tracked.log_epoch(0)
        tracked.log_epoch(1)
        tracked.close()
        assert any(k[0] == "wd2" for k in PROV4ML_DATA.artifacts)
        assert not os.path.exists("wd2_weight_dist.zarr")

    def test_close_idempotent(self, prov_run, monkeypatch):
        monkeypatch.chdir(prov_run)
        tracked = WeightDistributionTrackedModel("wd3", TinyModel())
        tracked.close()
        tracked.close()


class TestIndexedDatasetWrapper:
    def test_wraps_dataset(self):
        ds = torch.utils.data.TensorDataset(torch.arange(5))
        wrapped = IndexedDatasetWrapper(ds)
        assert len(wrapped) == 5
        idx, item = wrapped[2]
        assert idx == 2
