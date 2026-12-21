import json
import os
import shutil

import pytest
import prov.model as prov

from yprov4ml.constants import PROV4ML_DATA
from yprov4ml.provenance.provenance_graph import (
    create_prov_document,
    create_rocrate_in_dir,
    get_metric_stats_from_file,
    get_properties_from_file,
    save_prov_file,
)
from yprov4ml.prov2dot import main as prov2dot_main
from yprov4ml.utils.prov_utils import custom_prov_to_dot

import yprov4ml
from conftest import experiment_dir, metric_dir


@pytest.fixture
def sample_doc():
    doc = prov.ProvDocument()
    doc.set_default_namespace("http://example.org/")
    doc.add_namespace("ex", "http://example.org/")
    agent = doc.agent("tester")
    act = doc.activity("run1", other_attributes={"ex:label": "run1"})
    act.wasAssociatedWith(agent)
    ent = doc.entity("param1", other_attributes={"prov:value": "42"})
    act.used(ent)
    ent2 = doc.entity("out1")
    ent2.wasGeneratedBy(act)
    return doc


class TestCustomProvToDot:
    def test_produces_pydot(self, sample_doc):
        dot = custom_prov_to_dot(sample_doc)
        s = dot.to_string()
        assert "digraph" in s
        assert "param1" in s or "run1" in s

    def test_invalid_direction_falls_back(self, sample_doc):
        dot = custom_prov_to_dot(sample_doc, direction="XX")
        assert dot is not None


class TestSaveProvFile:
    def test_json_only(self, sample_doc, tmp_path):
        out = tmp_path / "prov.json"
        dot_name, svg_name = save_prov_file(sample_doc, str(out), create_graph=False, create_svg=False)
        assert out.exists()
        assert json.loads(out.read_text())
        assert dot_name is None and svg_name is None

    def test_graph_and_svg(self, sample_doc, tmp_path, prov_run):
        out = tmp_path / "prov.json"
        dot_name, svg_name = save_prov_file(sample_doc, str(out), create_graph=True, create_svg=True)
        assert dot_name and (tmp_path / dot_name).exists()
        if shutil.which("dot"):
            assert svg_name and (tmp_path / svg_name).exists()

    def test_svg_without_graph_raises(self, sample_doc, tmp_path):
        with pytest.raises(ValueError, match="Cannot create SVG"):
            save_prov_file(sample_doc, str(tmp_path / "p.json"), create_graph=False, create_svg=True)


class TestProv2Dot:
    def test_main_converts(self, sample_doc, tmp_path):
        src = tmp_path / "in.json"
        with open(src, "w") as f:
            sample_doc.serialize(f)
        prov2dot_main(str(src), str(tmp_path / "out.dot"))
        assert (tmp_path / "out.dot").exists()


class TestRoCrate:
    def test_creates_zip(self, tmp_path):
        (tmp_path / "a.txt").write_text("hello")
        (tmp_path / "b.csv").write_text("x,y\n1,2\n")
        crate_path = create_rocrate_in_dir(str(tmp_path))
        assert crate_path == f"{tmp_path}.zip"
        assert os.path.exists(crate_path)
        import zipfile
        with zipfile.ZipFile(crate_path) as z:
            names = z.namelist()
        assert any("a.txt" in n for n in names)


class TestGetPropertiesFromFile:
    @pytest.mark.parametrize("fname,expected_format", [
        ("g.dot", "application/dot"),
        ("m.csv", "text/csv"),
        ("p.svg", "image/svg+xml"),
        ("card.json", "text/json"),
        ("model.pt", "application/octet-stream"),
        ("code.py", "text/plain"),
        ("data.xyz", "xyz"),
    ])
    def test_formats(self, fname, expected_format):
        props = get_properties_from_file(fname)
        assert props["encodingFormat"] == expected_format


class TestMetricStats:
    def test_csv_stats(self, tmp_path):
        csv = tmp_path / "m.csv"
        csv.write_text("epoch,value,timestep\n0,0.5,100\n1,0.7,200\n2,0.9,300\n")
        mT, MT, mean, fin = get_metric_stats_from_file(str(csv))
        assert mT == 100 and MT == 300
        assert mean == 0.9 and fin == 0.9

    def test_nc_stats(self, tmp_path):
        import numpy as np
        import netCDF4 as nc
        path = tmp_path / "m.nc"
        ds = nc.Dataset(path, "w", format="NETCDF4")
        ds.createDimension("time", None)
        e = ds.createVariable("epochs", "i4", ("time",))
        v = ds.createVariable("values", "f8", ("time",))
        t = ds.createVariable("timestamps", "i8", ("time",))
        e[:] = [0, 1]
        v[:] = [0.5, 0.7]
        t[:] = [100, 200]
        ds.close()
        mT, MT, mean, fin = get_metric_stats_from_file(str(path))
        assert mT == 100 and MT == 200
        assert mean == pytest.approx(0.7)

    def test_zarr_stats(self, tmp_path):
        import zarr
        path = str(tmp_path / "m.zarr")
        g = zarr.open(path, mode="w")
        g.create_dataset("epochs", data=[0, 1], dtype="i4")
        g.create_dataset("values", data=[0.5, 0.7], dtype="f8")
        g.create_dataset("timestamps", data=[100, 200], dtype="i8")
        mT, MT, mean, fin = get_metric_stats_from_file(path)
        assert mT == 100 and MT == 200
        assert mean == pytest.approx(0.7)

    def test_unsupported_raises(self, tmp_path):
        f = tmp_path / "m.txt"
        f.write_text("x")
        with pytest.raises(ValueError, match="Unsupported file format"):
            get_metric_stats_from_file(str(f))


class TestEndToEndProvenance:
    def test_create_prov_document_adds_metric_entities(self, prov_run):
        yprov4ml.log_metric("acc", 0.5, is_input_to="data", is_output_to="Training")
        doc = create_prov_document()
        yprov4ml.end_run()
        assert doc is PROV4ML_DATA.root_provenance_doc

    def test_missing_metric_file_gives_empty_stats(self, prov_run):
        # metric logged but file not yet flushed -> stats should be empty, not crash
        yprov4ml.log_metric("acc", 0.5, is_output_to="Training")
        stats = get_metric_stats_from_file(
            str(metric_dir(prov_run) / "nonexistent_None_Training_GR0.csv")
        )
        assert stats == ("", "", "", "")
