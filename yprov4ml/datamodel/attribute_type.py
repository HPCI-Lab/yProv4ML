import sys

# Logging item kinds are plain strings
KIND_METRIC = 'metric'
KIND_FLOPS_PER_BATCH = 'flops_pb'
KIND_FLOPS_PER_EPOCH = 'flops_pe'
KIND_SYSTEM_METRIC = 'system'
KIND_EXECUTION_TIME = 'execution_time'
KIND_MODEL_VERSION = 'model_version'
KIND_FINAL_MODEL_VERSION = 'model_version_final'
KIND_PARAMETER = 'param'


def get_source_from_kind(kind: str) -> str:
    """
    Returns the source string based on the logging item kind.

    Parameters:
    -----------
    kind : str
        The type of logging item which determines the source.

    Returns:
    --------
    str
        The source string associated with the provided logging item kind.
    """
    if kind == KIND_METRIC or kind is None:
        return 'custom_metric'
    elif kind == KIND_FLOPS_PER_BATCH or kind == KIND_FLOPS_PER_EPOCH:
        return 'fvcore.nn.FlopCountAnalysis'
    elif kind == KIND_SYSTEM_METRIC:
        if sys.platform != 'darwin':
            return 'pyamdgpuinfo'
        else:
            return "apple_gpu"
    elif kind == KIND_EXECUTION_TIME:
        return 'std.time'
    elif kind == KIND_MODEL_VERSION or kind == KIND_FINAL_MODEL_VERSION:
        return 'torch'
    else:
        return ""
