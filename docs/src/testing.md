
# Testing 🧪

yProv4ML ships with a pytest-based test suite that exercises the whole public API: run lifecycle, metric/artifact logging, provenance document generation, the model/dataset wrappers, both logger integrations, and the utility modules.

## Running the tests

```bash
# from the repository root
python -m pytest tests/ -v
```

The suite expects the project dependencies to be installed (see [Installation](./installation.md)). Note that `fvcore` is currently incompatible with torch >= 2.6, so the tests are known to pass with `torch==2.5.1` / `torchvision==0.20.1` on Python 3.12.

## What is covered

The tests live in the `tests/` directory and are organized by module:

| File | Coverage |
|------|----------|
| `test_datamodel.py` | `MetricInfo` (csv/netCDF/zarr export, append, separators), `ArtifactInfo`, compressor strings, `get_file_type`, `get_source_from_kind` |
| `test_logging.py` | `start_run`/`end_run` lifecycle, `log_param`/`log_metric`/`log_artifact`/`log_model`/`log_dataset`/`log_system_metrics`/`log_execution_command`/`log_source_code`/`log_flops_*`, csv/netCDF/zarr metric files, periodic flushing, non-collecting ranks, getters round-trip |
| `test_wrappers.py` | `ProvenanceTrackedFunction`, `ProvenanceTrackedModel`, `WeightDistributionTrackedModel`, `IndexedDatasetWrapper` |
| `test_provenance.py` | prov→DOT/SVG conversion, RO-Crate zip export, metric statistics extraction, end-to-end `end_run` outputs |
| `test_itwinai_logger.py` | `ProvMLItwinAILogger` log-frequency and worker filtering, all `kind` values |
| `test_lightning.py` | `yProvMLLogger`/`yProvMLCallback` and a full `lightning.pytorch.Trainer` fit |
| `test_utils.py` | file/time/system utilities, `Tracker`, getters helpers |

Most tests run against a temporary `provenance_save_dir`, so no artifacts are written to the repository. Tests that need GraphViz (`create_svg=True`) require the `dot` binary; the suite skips those assertions gracefully when it is missing.
