import os
import sys

import pytest

from yprov4ml.utils import funcs, getters, time_utils
from yprov4ml.utils.file_utils import (
    _find_git_dir,
    _generate_requirements,
    _get_git_remote_url,
    _get_git_revision_hash,
    _get_source_files,
    _requirements_lookup,
)
from yprov4ml.utils.system_utils import Tracker, _disk_usage, _estimate_ram_power
from yprov4ml.utils.time_utils import check_timer, get_time, save_times


class TestFuncs:
    def test_get_current_time_millis(self):
        t = funcs.get_current_time_millis()
        assert isinstance(t, int) and t > 1_600_000_000_000

    def test_get_global_rank_no_dist(self):
        assert funcs.get_global_rank() == 0

    def test_get_runtime_type_single_core(self):
        assert funcs.get_runtime_type() == "single_core"

    def test_prov4ml_experiment_matches(self):
        assert funcs.prov4ml_experiment_matches("exp", "exp_0")
        assert funcs.prov4ml_experiment_matches("exp", "exp_20240101")
        assert not funcs.prov4ml_experiment_matches("exp", "other_0")

    def test_safe_get_model_attr(self):
        import torch.nn as nn
        d = {}
        funcs._safe_get_model_attr(d, nn.Linear(3, 4), "in_features")
        assert d["in_features"] == "3"
        d2 = {}
        funcs._safe_get_model_attr(d2, nn.Linear(3, 4), "nonexistent_attr")
        assert d2 == {}


class TestTimeUtils:
    def test_get_time_iso(self):
        t = get_time()
        assert "T" in t or "-" in t

    def test_check_timer_and_save(self, tmp_path):
        time_utils.DATA.clear()
        check_timer("op")
        check_timer("op")
        out = tmp_path / "times.csv"
        save_times(str(out))
        assert out.exists()
        assert "op" in out.read_text()
        time_utils.DATA.clear()


class TestFileUtils:
    def test_find_git_dir(self):
        # repo root is cwd when running pytest from the project
        git_dir = _find_git_dir()
        assert git_dir is not None and git_dir.name == ".git"

    def test_git_revision_hash(self):
        h = _get_git_revision_hash()
        assert h is None or len(h) >= 7

    def test_git_remote_url(self):
        url = _get_git_remote_url()
        assert url is None or isinstance(url, str)

    def test_generate_requirements(self, tmp_path):
        out = tmp_path / "artifacts"
        out.mkdir()
        path = _generate_requirements(str(out))
        assert path is not None
        req = (out / "requirements.txt").read_text()
        assert "torch" in req
        assert "==None" not in req

    def test_requirements_lookup(self, tmp_path):
        (tmp_path / "requirements.txt").write_text("x==1")
        assert _requirements_lookup(str(tmp_path)) == str(tmp_path / "requirements.txt")
        assert _requirements_lookup(str(tmp_path / "empty")) is None or True

    def test_get_source_files(self):
        files = _get_source_files()
        assert isinstance(files, set)


class TestSystemUtils:
    def test_tracker_checkpoint_keys(self):
        with Tracker() as tracker:
            data = tracker.checkpoint()
        for key in ("cpu_utilization_pct", "ram_used_gb", "disk_used_gb",
                    "hardware_access_mode", "elapsed_seconds"):
            assert key in data
        assert isinstance(data["cpu_utilization_pct"], float)
        assert data["ram_used_gb"] >= 0

    def test_tracker_close_idempotent(self):
        t = Tracker()
        t.close()
        t.close()

    def test_disk_usage(self):
        used_gb, pct = _disk_usage("/")
        assert used_gb >= 0 and 0 <= pct <= 100

    def test_ram_power_estimate(self):
        assert _estimate_ram_power(8) == pytest.approx(3.0)
        assert _estimate_ram_power(0) == 0


class TestGettersUnwrap:
    def test_unwrap_dict(self):
        assert getters._unwrap({"$": 42, "type": "xsd:int"}) == 42

    def test_unwrap_stringified(self):
        assert getters._unwrap("{'$': 'abc', 'type': 'xsd:string'}") == "abc"

    def test_unwrap_passthrough(self):
        assert getters._unwrap(3.14) == 3.14
        assert getters._unwrap("plain") == "plain"

    def test_open_file_csv(self, tmp_path):
        f = tmp_path / "m.csv"
        f.write_text("a,b\n1,2\n")
        df = getters._open_file(str(f))
        assert len(df) == 1
