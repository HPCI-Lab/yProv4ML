import os

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from yprov4ml.constants import PROV4ML_DATA
from yprov4ml.loggers.itwinai_logger import Logger
from yprov4ml.loggers.prov4ml_itwinai_logger import ProvMLItwinAILogger


@pytest.fixture
def logger(tmp_path):
    return ProvMLItwinAILogger(
        prov_user_namespace="www.example.org",
        experiment_name="itw_exp",
        provenance_save_dir=str(tmp_path),
        create_graph=False,
        create_svg=False,
    )


class TestItwinAILoggerBasics:
    def test_supported_kinds(self):
        assert "metric" in ProvMLItwinAILogger.supported_kinds
        assert "model" in ProvMLItwinAILogger.supported_kinds

    def test_log_freq_validation(self):
        with pytest.raises(ValueError):
            ProvMLItwinAILogger(log_freq="bogus")
        ProvMLItwinAILogger(log_freq="batch")
        ProvMLItwinAILogger(log_freq=5)

    def test_should_log_batch_freq(self):
        lg = ProvMLItwinAILogger(log_freq=2)
        lg.worker_rank = 0
        assert lg.should_log(batch_idx=0) is True
        assert lg.should_log(batch_idx=1) is False
        assert lg.should_log(batch_idx=2) is True
        assert lg.should_log(batch_idx=None) is True

    def test_should_log_epoch_freq_skips_batch(self):
        lg = ProvMLItwinAILogger(log_freq="epoch")
        lg.worker_rank = 0
        assert lg.should_log(batch_idx=None) is True
        assert lg.should_log(batch_idx=0) is False

    def test_should_log_worker_filter(self):
        lg = ProvMLItwinAILogger(log_freq="epoch", log_on_workers=1)
        lg.worker_rank = 0
        assert lg.should_log() is False
        lg.worker_rank = 1
        assert lg.should_log() is True


class TestItwinAILoggerIntegration:
    def test_context_manager_metric(self, logger, tmp_path):
        with logger.start_logging():
            logger.log(0.5, "acc", kind="metric", step=0)
            logger.log(0.9, "acc2", kind="metric", step=0, batch_idx=3)  # skipped: epoch freq
        run_dirs = [d for d in tmp_path.iterdir() if d.name.startswith("itw_exp_")]
        assert len(run_dirs) == 1
        metric_files = list(run_dirs[0].glob("metrics_GR*/*.csv"))
        names = [f.name for f in metric_files]
        assert any(n.startswith("acc_") for n in names)
        assert not any(n.startswith("acc2_") for n in names)

    def test_save_hyperparameters(self, logger):
        with logger.start_logging():
            logger.save_hyperparameters({"lr": 0.01, "epochs": 3})
        doc_entities = PROV4ML_DATA.entities
        assert any("lr" in str(k) for k in doc_entities)

    def test_log_model_kind(self, logger, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        model = nn.Linear(2, 2)
        with logger.start_logging():
            logger.log(model.state_dict(), "sd_model", kind="model", step=0)
        assert (tmp_path / "sd_model.pt").exists()

    def test_log_torch_dataloader(self, logger):
        ds = TensorDataset(torch.randn(4, 2))
        dl = DataLoader(ds, batch_size=2)
        with logger.start_logging():
            logger.log(dl, "train_dl", kind="torch")
        assert any(k[0] == "train_dl" for k in PROV4ML_DATA.artifacts)

    def test_log_execution_time(self, logger):
        with logger.start_logging():
            logger.log(1.5, "train_time", kind="execution_time")
        assert any(k[0] == "train_time" for k in PROV4ML_DATA.metrics)

    def test_log_system_metrics(self, logger):
        with logger.start_logging():
            logger.log(None, "sys", kind="system")
        # system metrics use hardware mode as context
        assert len(PROV4ML_DATA.metrics) > 0
