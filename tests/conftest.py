import pytest

import yprov4ml
from yprov4ml.constants import PROV4ML_DATA


@pytest.fixture(autouse=True)
def _reset_prov4ml_state():
    """Reset the global Prov4MLData singleton between tests."""
    PROV4ML_DATA.metrics.clear()
    PROV4ML_DATA.artifacts.clear()
    PROV4ML_DATA.entities.clear()
    PROV4ML_DATA.contexts.clear()
    PROV4ML_DATA.context_timestamps.clear()
    PROV4ML_DATA.used_edges.clear()
    PROV4ML_DATA.gen_edges.clear()
    PROV4ML_DATA.is_collecting = False
    yield
    PROV4ML_DATA.metrics.clear()
    PROV4ML_DATA.artifacts.clear()
    PROV4ML_DATA.entities.clear()
    PROV4ML_DATA.contexts.clear()
    PROV4ML_DATA.context_timestamps.clear()
    PROV4ML_DATA.used_edges.clear()
    PROV4ML_DATA.gen_edges.clear()
    PROV4ML_DATA.is_collecting = False


@pytest.fixture
def prov_run(tmp_path):
    """Start a collecting run rooted at tmp_path. Returns the save dir."""
    yprov4ml.start_run(
        experiment_name="test_exp",
        provenance_save_dir=str(tmp_path),
        metrics_file_type="csv",
        use_compressor=False,
        use_run_id=0,
    )
    return tmp_path


def experiment_dir(save_dir):
    return save_dir / "test_exp_0"


def metric_dir(save_dir):
    return experiment_dir(save_dir) / "metrics_GR0"


def artifacts_dir(save_dir):
    return experiment_dir(save_dir) / "artifacts_GR0"
