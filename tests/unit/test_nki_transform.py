import pytest

from tilelens.core.frontend.nki_transform import transform_code


def test_transform_code_rewrites_load():
    source_code = """
import numpy as np
sbuf_value = nl.load(x[2:4, None, ..., nl.arange(128)[None, :]], mask=mask)
"""
    expected_transformed_code = """\
import numpy as np
sbuf_value = nl.load(x, keys=(slice(2, 4, None), None, ..., nl.arange(128)[None, :]), mask=mask)\
"""
    assert transform_code(source_code) == expected_transformed_code


def test_transform_code_rewrites_store():
    source_code = """
import numpy as np
nl.store(x[2:4, None, ..., nl.arange(128)[None, :]], sbuf_value, mask=mask)
"""
    expected_transformed_code = """\
import numpy as np
nl.store(x, keys=(slice(2, 4, None), None, ..., nl.arange(128)[None, :]), value=sbuf_value, mask=mask)\
"""
    assert transform_code(source_code) == expected_transformed_code


def test_transform_code_rewrites_load_transpose2d():
    source_code = """
import numpy as np
sbuf_value_t = nl.load_transpose2d(x[2:4, None, ..., nl.arange(128)[None, :]], mask=mask)
"""
    expected_transformed_code = """\
import numpy as np
sbuf_value_t = nl.load_transpose2d(x, keys=(slice(2, 4, None), None, ..., nl.arange(128)[None, :]), mask=mask)\
"""
    assert transform_code(source_code) == expected_transformed_code


@pytest.mark.parametrize(
    "source, expected",
    [
        # the tensor passed by keyword
        ("nl.store(dst=out[i, j], value=v)", "nl.store(dst=out, keys=(i, j), value=v)"),
        ("nl.store(value=v, dst=out[i])", "nl.store(value=v, dst=out, keys=i)"),
        ("t = nl.load(src=x[i, j], mask=m)", "t = nl.load(src=x, keys=(i, j), mask=m)"),
        ("t = nl.load_transpose2d(src=x[i])", "t = nl.load_transpose2d(src=x, keys=i)"),
        # parameters after the tensor are passed by name, after the keys
        ("t = nl.load(x[i], m)", "t = nl.load(x, keys=i, mask=m)"),
        ("nl.store(out[i], v, m)", "nl.store(out, keys=i, value=v, mask=m)"),
        ("nl.store(out[i], **kw)", "nl.store(out, keys=i, **kw)"),
        # nested in another call
        (
            "nl.store(o[i], nl.copy(nl.load(src=x[i])))",
            "nl.store(o, keys=i, value=nl.copy(nl.load(src=x, keys=i)))",
        ),
    ],
)
def test_transform_code_passes_keys_of_subscripted_accesses(source, expected):
    assert transform_code(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        # a whole tensor: the builder's signatures follow NKI's
        "nl.store(out, v)",
        "nl.store(dst=out, value=v)",
        "t = nl.load(x)",
        "nl.store(*args)",  # cannot be bound statically
        "t = nl.load(**kw)",  # the tensor is in **kw
        "nl.store(out[i], v, m, extra)",  # too many positional arguments
        "t = np.load(x[i])",  # not an `nl` call
    ],
)
def test_transform_code_leaves_other_calls_alone(source):
    assert transform_code(source) == source
