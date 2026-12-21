import os

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from yprov4ml.loggers.base import yProvMLCallback, yProvMLLogger


class TinyPLModule(__import__("lightning.pytorch", fromlist=["LightningModule"]).LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 1)
        self.loss_fn = torch.nn.MSELoss()

    def forward(self, x):
        return self.layer(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self.loss_fn(self(x), y)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)

    def train_dataloader(self):
        ds = TensorDataset(torch.randn(16, 4), torch.randn(16, 1))
        return DataLoader(ds, batch_size=4)


@pytest.fixture
def pl_logger(tmp_path):
    return yProvMLLogger(
        experiment_name="pl_exp",
        provenance_save_dir=str(tmp_path),
        metrics_file_type="csv",
        use_compressor=False,
        create_graph=False,
        create_svg=False,
        create_card=False,
        log_system=False,
    )


class TestYProvMLLogger:
    def test_properties(self, pl_logger, tmp_path):
        assert pl_logger.name == "pl_exp"
        assert pl_logger.save_dir == str(tmp_path)
        assert pl_logger.context == "Training_0"

    def test_log_metrics_and_params(self, pl_logger):
        from yprov4ml.constants import PROV4ML_DATA
        pl_logger.log_metrics({"acc": 0.5, "epoch": 0}, step=0)
        pl_logger.log_hyperparams({"lr": 0.01})
        assert ("acc_0", "Training_0") in PROV4ML_DATA.metrics
        assert "lr" in PROV4ML_DATA.entities

    def test_finalize_ends_run(self, pl_logger):
        result = pl_logger.finalize("finished")
        assert result is None  # finalize returns None; run ended
        # second finalize is a no-op
        pl_logger.finalize("finished")


class TestLightningIntegration:
    def test_trainer_run(self, pl_logger, tmp_path):
        import lightning.pytorch as pl

        model = TinyPLModule()
        trainer = pl.Trainer(
            max_epochs=1,
            logger=pl_logger,
            callbacks=[yProvMLCallback(model_name="tiny_pl")],
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(model)

        # run dir was created and contains a prov json
        run_dirs = [d for d in tmp_path.iterdir() if d.name.startswith("pl_exp_")]
        assert len(run_dirs) == 1
        assert any(f.suffix == ".json" and f.name.startswith("prov_") for f in run_dirs[0].iterdir())
        # metrics were flushed
        metric_files = list(run_dirs[0].glob("metrics_GR*/*.csv"))
        assert len(metric_files) > 0
