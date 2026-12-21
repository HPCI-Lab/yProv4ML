import os
from typing import Optional, Union, Tuple

from yprov4ml.constants import PROV4ML_DATA
from yprov4ml.utils import flops_utils
from yprov4ml.provenance.provenance_graph import create_prov_document, create_rocrate_in_dir, save_prov_file
from yprov4ml.prov2card import create_workflow_card
from yprov4ml.utils.file_utils import _requirements_lookup, _generate_requirements

def start_run(
        experiment_name: str,
        prov_user_namespace: Optional[str] = None,
        provenance_save_dir: Optional[str] = None,
        collect_all_processes: Optional[bool] = False,
        save_after_n_logs: Optional[int] = 100,
        rank : Optional[int] = None, 
        metrics_file_type: str = "csv",
        csv_separator : str = ",", 
        use_compressor: Optional[Union[str, bool]] = None,
        use_run_id: Optional[int] = None, 
    ) -> None:
    global PROV4ML_DATA
    PROV4ML_DATA.start_run(
        experiment_name=experiment_name, 
        prov_save_path=provenance_save_dir, 
        user_namespace=prov_user_namespace, 
        collect_all_processes=collect_all_processes, 
        save_after_n_logs=save_after_n_logs, 
        rank=rank, 
        metrics_file_type=metrics_file_type,
        csv_separator=csv_separator,
        use_compressor=use_compressor,
        use_run_id=use_run_id,
    )

    flops_utils._init_flops_counters()

def end_run(
        create_graph: Optional[bool] = False,
        create_svg: Optional[bool] = False,
        crate_ro_crate: Optional[bool] = False,
        create_card : Optional[bool] = False,
    ) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]]:
    if not PROV4ML_DATA.is_collecting: return

    filename = _generate_requirements(f"./{get_artifacts_dir()}") or _requirements_lookup(f"./{get_artifacts_dir()}")
    if filename: 
        PROV4ML_DATA.add_artifact("Requirements", filename)
    
    if PROV4ML_DATA.source_code_required: 
        PROV4ML_DATA.add_source_code()

    PROV4ML_DATA.save_all_metrics()

    PROV4ML_DATA.finalize_activities()

    doc = create_prov_document()
   
    graph_filename = f'prov_{PROV4ML_DATA.PROV_JSON_NAME}.json'
    
    if not os.path.exists(PROV4ML_DATA.EXPERIMENT_DIR):
        os.makedirs(PROV4ML_DATA.EXPERIMENT_DIR, exist_ok=True)
    
    path_graph = os.path.join(PROV4ML_DATA.EXPERIMENT_DIR, graph_filename)
    dot_path, svg_path = save_prov_file(doc, path_graph, create_graph, create_svg)

    crate_path = None
    if crate_ro_crate: 
        crate_path = create_rocrate_in_dir(PROV4ML_DATA.EXPERIMENT_DIR)

    card_path = None
    if create_card: 
        card_path = create_workflow_card(PROV4ML_DATA.EXPERIMENT_DIR, PROV4ML_DATA.EXPERIMENT_DIR)

    return path_graph, dot_path, svg_path, crate_path, card_path

def get_artifacts_dir(): 
    return PROV4ML_DATA.ARTIFACTS_DIR

def get_run_dir(): 
    return PROV4ML_DATA.EXPERIMENT_DIR

# --- Compatibility layer for INTERTWIN-AI ---
def log_provenance_documents(create_graph: Optional[bool] = False, create_svg: Optional[bool] = False, crate_ro_crate: Optional[bool]=False) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]]:
    return end_run(create_graph, create_svg, crate_ro_crate)
# --- Compatibility layer for INTERTWIN-AI ---
