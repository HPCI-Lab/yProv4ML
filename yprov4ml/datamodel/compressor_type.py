import numcodecs

# Compressor names are plain strings
COMPRESSOR_NONE = "none"
COMPRESSOR_ZIP = "zip"
COMPRESSOR_BLOSC_ZSTD = "blosc_zstd"
COMPRESSOR_LZ4 = "l4"

COMPRESSORS_FOR_ZARR = [COMPRESSOR_BLOSC_ZSTD, COMPRESSOR_LZ4]


def compressor_to_type(comp):
    if comp in (None, False, "", COMPRESSOR_NONE):
        return None
    if comp is True or comp == COMPRESSOR_ZIP:
        return "zip"
    if comp == COMPRESSOR_BLOSC_ZSTD:
        return numcodecs.Blosc(cname='zstd')
    if comp == COMPRESSOR_LZ4:
        return numcodecs.lz4.LZ4()
    raise AttributeError(f">compressor_to_type(): compressor {comp} not found")
