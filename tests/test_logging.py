import json
import os

import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import yprov4ml
from yprov4ml.constants import PROV4ML_DATA
from yprov4ml.utils import getters

from conftest import experiment_dir, metric_dir, artifacts_dir


def _load_prov_json(save_dir):
    run_dir = experiment_dir(save_dir)
    jsons = [f for f in run_dir.iterdir() if f.name.startswith("prov_") and f.suffix == ".json"]
    assert len(jsons) == 1, f"expected one prov json in {run_dir}, got {jsons}"
    with open(jsons[0]) as f:
        return json.load(f), jsons[0]


class TestRunLifecycle:
    def test_end_run_without_start_returns_none(self):
        assert yprov4ml.end_run() is None

    def test_start_run_creates_dirs(self, prov_run):
        exp = experiment_dir(prov_run)
        assert exp.is_dir()
        assert (exp / "artifacts_GR0").is_dir()
        assert (exp / "metrics_GR0").is_dir()
        assert PROV4ML_DATA.is_collecting is True
        assert yprov4ml.get_artifacts_dir().endswith("artifacts_GR0")
        assert yprov4ml.get_run_dir() == str(exp)

    def test_end_run_produces_prov_json_and_dot(self, prov_run):
        yprov4ml.log_param("lr", 0.001, is_input_to="data", is_output_to="Training")
        yprov4ml.log_metric("acc", 0.9, is_output_to="Training")
        result = yprov4ml.end_run(create_graph=True)

        path_graph, dot_path, svg_path, crate_path, card_path = result
        assert os.path.exists(path_graph)
        assert dot_path is not None and os.path.exists(experiment_dir(prov_run) / dot_path)
        assert svg_path is None and crate_path is None and card_path is None

        doc, _ = _load_prov_json(prov_run)
        for key in ("entity", "activity", "agent"):
            assert key in doc
        assert len(doc["entity"]) > 0
        assert len(doc["activity"]) > 0

    def test_end_run_with_svg_rocrate_card(self, prov_run):
        yprov4ml.log_metric("loss", 1.0, is_output_to="Training")
        result = yprov4ml.end_run(create_graph=True, create_svg=True, crate_ro_crate=True, create_card=True)
        path_graph, dot_path, svg_path, crate_path, card_path = result
        assert svg_path and os.path.exists(experiment_dir(prov_run) / svg_path)
        assert crate_path and os.path.exists(crate_path)
        assert card_path

    def test_metrics_csv_written(self, prov_run):
        for v in (0.1, 0.2, 0.3):
            yprov4ml.log_metric("loss", v, is_output_to="Training", step=0)
        yprov4ml.end_run()

        csvs = list(metric_dir(prov_run).glob("loss_*_Training_GR0.csv"))
        assert len(csvs) == 1
        df = pd.read_csv(csvs[0])
        assert len(df) == 3
        assert list(df["value"]) == [0.1, 0.2, 0.3]

    def test_metric_periodic_flush(self, tmp_path):
        yprov4ml.start_run(
            experiment_name="flush_exp",
            provenance_save_dir=str(tmp_path),
            metrics_file_type="csv",
            use_compressor=False,
            use_run_id=0,
            save_after_n_logs=2,
        )
        # after 2 logs the metric file should already exist on disk
        yprov4ml.log_metric("m", 1.0, is_output_to="ctx")
        yprov4ml.log_metric("m", 2.0, is_output_to="ctx")
        flushed = list((tmp_path / "flush_exp_0" / "metrics_GR0").glob("m_*.csv"))
        assert len(flushed) == 1
        yprov4ml.end_run()

    def test_netcdf_metrics(self, tmp_path):
        yprov4ml.start_run(
            experiment_name="nc_exp",
            provenance_save_dir=str(tmp_path),
            metrics_file_type="nc",
            use_compressor=False,
            use_run_id=0,
        )
        yprov4ml.log_metric("acc", 0.5, is_output_to="Training")
        yprov4ml.end_run()
        ncs = list((tmp_path / "nc_exp_0" / "metrics_GR0").glob("acc_*.nc"))
        assert len(ncs) == 1

    def test_zarr_metrics(self, tmp_path):
        yprov4ml.start_run(
            experiment_name="zarr_exp",
            provenance_save_dir=str(tmp_path),
            metrics_file_type="zarr",
            use_compressor="none",
            use_run_id=0,
        )
        yprov4ml.log_metric("acc", 0.5, is_output_to="Training")
        yprov4ml.log_metric("acc", 0.6, is_output_to="Training")
        yprov4ml.end_run()
        zarrs = list((tmp_path / "zarr_exp_0" / "metrics_GR0").glob("acc_*.zarr"))
        assert len(zarrs) == 1
        import zarr
        g = zarr.open(str(zarrs[0]), mode="r")
        assert g["values"].shape[0] == 2

    def test_csv_separator(self, tmp_path):
        yprov4ml.start_run(
            experiment_name="sep_exp",
            provenance_save_dir=str(tmp_path),
            metrics_file_type="csv",
            csv_separator=";",
            use_compressor=False,
            use_run_id=0,
        )
        yprov4ml.log_metric("m", 1.0, is_output_to="ctx")
        yprov4ml.end_run()
        csv = next((tmp_path / "sep_exp_0" / "metrics_GR0").glob("m_*.csv"))
        assert csv.read_text().splitlines()[0] == "epoch;value;timestep"

    def test_non_collecting_rank(self, tmp_path):
        yprov4ml.start_run(
            experiment_name="rank_exp",
            provenance_save_dir=str(tmp_path),
            metrics_file_type="csv",
            use_compressor=False,
            use_run_id=0,
            rank=1,
            collect_all_processes=False,
        )
        assert PROV4ML_DATA.is_collecting is False
        yprov4ml.log_metric("m", 1.0, is_output_to="ctx")  # no-op
        assert yprov4ml.end_run() is None

    def test_collecting_resumes_after_non_collecting(self, tmp_path):
        # regression: non-collecting run must not permanently disable logging
        yprov4ml.start_run(
            experiment_name="r1", provenance_save_dir=str(tmp_path),
            metrics_file_type="csv", use_compressor=False, use_run_id=0, rank=1,
        )
        assert PROV4ML_DATA.is_collecting is False
        yprov4ml.start_run(
            experiment_name="r2", provenance_save_dir=str(tmp_path),
            metrics_file_type="csv", use_compressor=False, use_run_id=0,
        )
        assert PROV4ML_DATA.is_collecting is True
        yprov4ml.log_metric("m", 1.0, is_output_to="ctx")
        yprov4ml.end_run()
        assert list((tmp_path / "r2_0" / "metrics_GR0").glob("m_*.csv"))

    def test_use_run_id_deterministic(self, tmp_path):
        yprov4ml.start_run(
            experiment_name="rid", provenance_save_dir=str(tmp_path),
            metrics_file_type="csv", use_compressor=False, use_run_id=42,
        )
        assert (tmp_path / "rid_42").is_dir()
        yprov4ml.end_run()


class TestLoggingFunctions:
    def test_log_param_creates_entity(self, prov_run):
        yprov4ml.log_param("batch_size", 32, is_input_to="config", is_output_to="Training")
        yprov4ml.end_run()
        doc, _ = _load_prov_json(prov_run)
        assert "batch_size" in doc["entity"]

    def test_log_param_without_contexts(self, prov_run):
        yprov4ml.log_param("epochs", 10)
        yprov4ml.end_run()
        doc, _ = _load_prov_json(prov_run)
        assert "epochs" in doc["entity"]

    def test_log_artifact(self, prov_run):
        f = prov_run / "data.csv"
        f.write_text("a,b\n1,2\n")
        yprov4ml.log_artifact("my_data", str(f), is_output_to="Training")
        yprov4ml.end_run()
        doc, _ = _load_prov_json(prov_run)
        assert "my_data" in doc["entity"]

    def test_log_model(self, prov_run, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        yprov4ml.log_model("mymodel", model, is_input_to="data", is_output_to="Training", log_model_layers=True)
        assert (tmp_path / "mymodel.pt").exists()
        layers_json = artifacts_dir(prov_run) / "mymodel" / "mymodel_layers_description.json"
        assert layers_json.exists()
        yprov4ml.end_run()
        doc, _ = _load_prov_json(prov_run)
        assert "mymodel" in doc["entity"]
        assert doc["entity"]["mymodel"]["prov:type"] == "provml:Model"

    def test_save_model_version(self, prov_run, monkeypatch):
        monkeypatch.chdir(prov_run)
        sd = {"w": torch.randn(2, 2)}
        yprov4ml.save_model_version("ver_model", sd, is_output_to="Training")
        assert (prov_run / "ver_model.pt").exists()
        loaded = torch.load(prov_run / "ver_model.pt")
        assert torch.allclose(loaded["w"], sd["w"])

    def test_log_dataset_dataloader(self, prov_run):
        ds = TensorDataset(torch.randn(16, 4), torch.randint(0, 2, (16,)))
        dl = DataLoader(ds, batch_size=4, shuffle=True)
        yprov4ml.log_dataset("train_ds", dl, is_input_to="data", is_output_to="Training")
        yprov4ml.end_run()
        doc, _ = _load_prov_json(prov_run)
        assert "train_ds" in doc["entity"]

    def test_log_dataset_plain_dataset(self, prov_run):
        ds = TensorDataset(torch.randn(8, 3))
        yprov4ml.log_dataset("plain_ds", ds, is_input_to="data")
        yprov4ml.end_run()
        doc, _ = _load_prov_json(prov_run)
        assert "plain_ds" in doc["entity"]

    def test_log_dataset_checksum_deterministic(self, prov_run):
        from yprov4ml.logging_aux import compute_dataset_checksum
        ds = TensorDataset(torch.arange(8).float().view(4, 2))
        assert compute_dataset_checksum(ds) == compute_dataset_checksum(ds)

    def test_log_system_metrics(self, prov_run):
        yprov4ml.log_system_metrics(is_output_to="Training")
        yprov4ml.end_run()
        doc, _ = _load_prov_json(prov_run)
        # system metrics are logged under the hardware access mode context
        assert any(e.get("prov:type") == "provml:Metric" for e in doc["entity"].values())

    def test_log_execution_command(self, prov_run):
        yprov4ml.log_execution_command("python train.py --epochs 3", path="train.py")
        yprov4ml.end_run()
        doc, _ = _load_prov_json(prov_run)
        assert "execution_command" in doc["entity"]
        assert "reproducibility_command" in doc["entity"]

    def test_log_source_code(self, prov_run):
        yprov4ml.log_source_code(use_git=False)
        yprov4ml.end_run()
        # just ensure end_run completes with source code collection enabled
        assert experiment_dir(prov_run).is_dir()

    def test_log_flops(self, prov_run):
        model = nn.Linear(4, 2)
        batch = (torch.randn(2, 4), torch.randint(0, 2, (2,)))
        yprov4ml.log_flops_per_batch("flops_batch", model, batch, is_output_to="Training")
        ds = TensorDataset(torch.randn(4, 4), torch.randint(0, 2, (4,)))
        yprov4ml.log_flops_per_epoch("flops_epoch", model, ds, is_output_to="Training")
        yprov4ml.end_run()
        doc, _ = _load_prov_json(prov_run)
        assert any("flops" in name for name in doc["entity"])


class TestGetters:
    def test_list_and_get_functions(self, prov_run):
        yprov4ml.log_param("lr", 0.01, is_input_to="cfg", is_output_to="Training")
        yprov4ml.log_metric("acc", 0.5, is_input_to="data", is_output_to="Training")
        yprov4ml.log_metric("acc", 0.7, is_input_to="data", is_output_to="Training")
        path_graph, *_ = yprov4ml.end_run()

        doc = _load_prov_json(prov_run)[0]
        activities = getters.list_activities(doc)
        entities = getters.list_entities(doc)
        assert len(activities) > 0 and len(entities) > 0
        assert "lr" in entities

        # "lr" is an entity holding the hyperparameter value
        assert float(getters.get_parameter(doc, "lr", "value")) == pytest.approx(0.01)

        metrics_df = getters.list_metrics(doc, context="Training", source="data")
        assert len(metrics_df) == 1
        assert metrics_df.iloc[0]["label"] == "acc"

        paths = getters.list_metric_paths(doc, context="Training", source="data")
        assert len(paths) == 1

        df = getters.get_metric(path_graph, name="acc", context="Training", source="data")
        assert df is not None
        assert len(df) == 2

    def test_list_runs_and_provjson(self, prov_run):
        yprov4ml.end_run()
        runs = getters.list_runs_in_proj(prov_run)
        assert len(runs) == 1
        jsons = getters.list_provjson_in_proj(prov_run)
        assert len(jsons) == 1
        assert jsons[0].suffix == ".json"
