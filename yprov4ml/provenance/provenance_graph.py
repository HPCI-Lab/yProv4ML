
import os
import prov
import prov.model as prov
from rocrate.rocrate import ROCrate
from pathlib import Path
import math

from yprov4ml.constants import PROV4ML_DATA

import os
import prov.model as prov
import pandas as pd

from yprov4ml.utils.prov_utils import custom_prov_to_dot
from yprov4ml.utils.time_utils import get_time


import math
import pandas as pd
import xarray as xr

def get_metric_stats_from_file(metric_file_path: str):
    if not os.path.exists(metric_file_path):
        return "", "", "", ""
    # CSV Files
    mT, MT, mean, fin = "", "", "", ""
    if metric_file_path.endswith(".csv"): 
        data = pd.read_csv(metric_file_path)
        try: 
            mT = data["timestep"].min()
            MT = data["timestep"].max()
            mean = data["value"].max()
            fin = data["value"].max() 
        except: pass
    # NetCDF Files (.nc)
    elif metric_file_path.endswith(".nc"):
        ds = xr.open_dataset(metric_file_path)
        mT = ds["timestamps"].min().item()
        MT = ds["timestamps"].max().item()
        mean = ds["values"].max().item()
        fin = ds["values"].max().item()
        ds.close()
    # Zarr Files (.zarr)
    elif metric_file_path.endswith(".zarr") or metric_file_path.endswith("/"):
        import numpy as np
        import zarr
        g = zarr.open(metric_file_path, mode="r")
        timestamps = np.asarray(g["timestamps"][:])
        values = np.asarray(g["values"][:])
        mT = float(timestamps.min())
        MT = float(timestamps.max())
        mean = float(values.max())
        fin = float(values.max())
    
    else:
        raise ValueError(f"Unsupported file format: {metric_file_path}")
    # Handle NaNs and non-numeric values; stats may be ints (timestamps)
    def _clean(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return ""
        return "" if math.isnan(f) else f

    mT, MT, mean, fin = _clean(mT), _clean(MT), _clean(mean), _clean(fin)

    return mT, MT, mean, fin

def create_prov_document() -> prov.ProvDocument:
    
    doc = PROV4ML_DATA.root_provenance_doc
    PROV4ML_DATA.user_ag.add_attributes({f"{PROV4ML_DATA.PROV_PREFIX}:endedAtTime": get_time()})

    for (name, is_output_to) in PROV4ML_DATA.metrics.keys():
        is_input_to = PROV4ML_DATA.metrics[(name, is_output_to)].is_input_to
        metric_file_path = os.path.join(PROV4ML_DATA.METRIC_DIR, f"{name}_{str(is_input_to)}_{str(is_output_to)}_GR{PROV4ML_DATA.global_rank}.{PROV4ML_DATA.metrics_file_type}")

        mT, MT, mean, fin = get_metric_stats_from_file(metric_file_path)

        attrs = {
            f"{PROV4ML_DATA.PROV_PREFIX}:type": "provml:Metric", 
            f'{PROV4ML_DATA.yProv_PREFIX}:context': str(is_output_to),
            f'{PROV4ML_DATA.yProv_PREFIX}:source': str(is_input_to), 
            f'{PROV4ML_DATA.PROV_PREFIX}:startedAtTime': mT,
            f'{PROV4ML_DATA.PROV_PREFIX}:endedAtTime': MT,
            f'{PROV4ML_DATA.yProv_PREFIX}:meanMetricValue': mean,
            f'{PROV4ML_DATA.PROV_PREFIX}:finalMetricValue': fin,
        }
        PROV4ML_DATA.add_artifact(name,metric_file_path,0,is_input_to=is_input_to, is_output_to=is_output_to, attributes=attrs)
    
    return doc

def save_prov_file(
        doc : prov.ProvDocument,
        prov_file : str,
        create_graph : bool =False, 
        create_svg : bool =False
    ) -> None:
    """
    Save the provenance document to a file.

    Parameters:
    -----------
    doc : prov.ProvDocument
        The provenance document to save.
    prov_file : str
        The path to the file where the provenance document will be saved.
    create_graph : bool 
        A flag to indicate if a graph should be created. Defaults to False.
    create_svg : bool
        A flag to indicate if an SVG should be created. Defaults to False.
    
    Returns:
        None
    """

    with open(prov_file, 'w') as prov_graph:
        doc.serialize(prov_graph)

    if create_svg and not create_graph:
        raise ValueError("Cannot create SVG without creating the graph.")

    out_dir = os.path.dirname(os.path.abspath(prov_file))

    dot_filename = None
    if create_graph:
        dot_filename = os.path.basename(prov_file).replace(".json", ".dot")
        path_dot = os.path.join(out_dir, dot_filename)
        with open(path_dot, 'w') as prov_dot:
            prov_dot.write(custom_prov_to_dot(doc).to_string())

    svg_filename = None
    if create_svg:
        svg_filename = os.path.basename(prov_file).replace(".json", ".svg")
        path_svg = os.path.join(out_dir, svg_filename)
        os.system(f"dot -Tsvg {path_dot} > {path_svg}")

    return dot_filename, svg_filename

def get_properties_from_file(file : str):
    if file.endswith(".dot"): 
        return {
            "name": "pygraphviz provenance graph file",
            "encodingFormat": "application/dot"
        }
    elif file.endswith(".csv"): 
        return {
            "name": "metric",
            "encodingFormat": "text/csv"
        }
    elif file.endswith(".svg"): 
        return {
            "name": "pygraphviz svg provenance graph file",
            "encodingFormat": "image/svg+xml"
        }
    elif file.endswith(".json") and "/" not in file: 
        return {
            "name": "provenance JSON file",
            "encodingFormat": "text/json"
        }
    elif file.endswith(".json") and "/" in file: 
        return {
            "name": "JSON property description",
            "encodingFormat": "text/json"
        }
    elif file.endswith(".pt") or file.endswith(".pth"): 
        return {
            "name": "pytorch model checkpoint",
            "encodingFormat": "application/octet-stream"
        }
    elif file.endswith(".py"): 
        return {
            "name": "python source file",
            "encodingFormat": "text/plain"
        }
    else: 
        return {
            "name": file,
            "encodingFormat": f"{file.split('.')[-1]}",
        }

def create_rocrate_in_dir(directory): 
    crate_path = f"{directory}.zip"
    crate = ROCrate()

    for (d, _, fs) in os.walk(directory):
        for f in fs:
            file_path = d + "/" + f
            if Path(file_path).exists():
                property = get_properties_from_file(file_path)
                property["@type"] = "File"
                rel_path = os.path.relpath(file_path, directory)
                crate.add_file(file_path, dest_path=rel_path, properties=property)

    # crate.write("exp_crate")
    crate.write_zip(crate_path)
    return crate_path