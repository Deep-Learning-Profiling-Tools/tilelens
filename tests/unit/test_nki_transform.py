from tilelens.core.frontend.nki_transform import transform_code


def test_transform_code_rewrites_load():
    source_code = """
import numpy as np
sbuf_value = nl.load(x[2:4, None, ..., nl.arange(128)[None, :]], mask=mask)
"""
    expected_transformed_code = """\
import numpy as np
sbuf_value = nl.load(x, (slice(2, 4, None), None, ..., nl.arange(128)[None, :]), mask=mask)\
"""
    assert transform_code(source_code) == expected_transformed_code


def test_transform_code_rewrites_store():
    source_code = """
import numpy as np
nl.store(x[2:4, None, ..., nl.arange(128)[None, :]], sbuf_value, mask=mask)
"""
    expected_transformed_code = """\
import numpy as np
nl.store(x, (slice(2, 4, None), None, ..., nl.arange(128)[None, :]), sbuf_value, mask=mask)\
"""
    assert transform_code(source_code) == expected_transformed_code


def test_transform_code_rewrites_load_transpose2d():
    source_code = """
import numpy as np
sbuf_value_t = nl.load_transpose2d(x[2:4, None, ..., nl.arange(128)[None, :]], mask=mask)
"""
    expected_transformed_code = """\
import numpy as np
sbuf_value_t = nl.load_transpose2d(x, (slice(2, 4, None), None, ..., nl.arange(128)[None, :]), mask=mask)\
"""
    assert transform_code(source_code) == expected_transformed_code


def test_transform_code_rewrites_dma_wherever_the_isa_module_is_named():
    import types

    isa = types.ModuleType("neuronxcc.nki.isa")  # stands in for NKI's module
    namespace = {"ni": isa, "nki": types.SimpleNamespace(isa=isa), "other": types}
    source_code = """
nisa.dma_copy(dst=o[i], src=x[i])
nki.isa.dma_copy(dst=o[i], src=x[i])
ni.dma_transpose(x[i])
other.dma_copy(dst=o[i], src=x[i])
"""
    expected_transformed_code = """\
nisa.dma_copy(dst=o, dst_keys=i, src=x, src_keys=i)
nki.isa.dma_copy(dst=o, dst_keys=i, src=x, src_keys=i)
ni.dma_transpose(x, src_keys=i)
other.dma_copy(dst=o[i], src=x[i])\
"""
    assert transform_code(source_code, namespace) == expected_transformed_code
