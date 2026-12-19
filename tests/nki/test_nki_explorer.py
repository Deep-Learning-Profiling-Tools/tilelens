import pytest

from triton_viz.tools import nki_explorer
from triton_viz.tools.nki_explorer import export_parquet


def test_export_parquet_reuses_only_complete_nonempty_required_tables(
    tmp_path, monkeypatch
):
    parquet = tmp_path / "explorer_parquet"
    parquet.mkdir()
    (parquet / "Instruction.parquet").write_bytes(b"instruction")
    (parquet / "ActiveTime.parquet").write_bytes(b"active")

    def unexpected_popen(*args, **kwargs):
        raise AssertionError("complete parquet should not launch Explorer")

    monkeypatch.setattr(nki_explorer.subprocess, "Popen", unexpected_popen)
    assert export_parquet(tmp_path) == parquet


def test_export_parquet_reports_early_explorer_failure(tmp_path, monkeypatch):
    class FailedProcess:
        def poll(self):
            return 9

    def failed_popen(*args, stdout, stderr, **kwargs):
        stdout.write("out")
        stderr.write("bad schema")
        stdout.flush()
        stderr.flush()
        return FailedProcess()

    monkeypatch.setattr(nki_explorer.subprocess, "Popen", failed_popen)
    with pytest.raises(RuntimeError, match="bad schema"):
        export_parquet(tmp_path)


def _write(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(rows), path)


def _explorer_writing_parts(parquet_dir, summary_vector_count=2):
    """A stand-in for the 2.34 Explorer: numbered parts, the done line, and no exit."""

    class Running:
        terminated = False

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    def popen(*args, stdout, stderr, **kwargs):
        parquet_dir.mkdir()
        _write(parquet_dir / "Instruction_3.parquet",
               [{"id": 2, "engine": "Vector", "start_ts": 20, "pcore_idx": None}])
        _write(parquet_dir / "Instruction_0.parquet",
               [{"id": 1, "engine": "Vector", "start_ts": 10, "pcore_idx": 0}])
        _write(parquet_dir / "ActiveTime.parquet", [{"engine": "vector", "start_ts": 10}])
        _write(parquet_dir / "Flow_1.parquet", [{"in_id": 1, "out_id": 2, "gap_time": None}])
        _write(parquet_dir / "Flow_4.parquet", [{"in_id": 2, "out_id": 1, "gap_time": 7}])
        _write(parquet_dir / "Summary.parquet",
               [{"vector_engine_instruction_count": summary_vector_count,
                 "tensor_engine_instruction_count": 0}])
        stdout.write("All of the available Neuron Explorer metrics are viewable as Parquet files.\n")
        stdout.flush()
        return Running()

    return popen


def test_export_parquet_merges_numbered_parts(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    parquet = tmp_path / "explorer_parquet"
    monkeypatch.setattr(nki_explorer.subprocess, "Popen", _explorer_writing_parts(parquet))
    assert export_parquet(tmp_path, timeout_s=5) == parquet
    instructions = pq.read_table(parquet / "Instruction.parquet").to_pylist()
    assert [row["id"] for row in instructions] == [1, 2]
    flow = pq.read_table(parquet / "Flow.parquet").to_pylist()
    assert sorted((row["in_id"], row["out_id"], row["gap_time"]) for row in flow) == [(1, 2, None), (2, 1, 7)]


def test_export_parquet_rejects_parts_that_disagree_with_summary(tmp_path, monkeypatch):
    parquet = tmp_path / "explorer_parquet"
    monkeypatch.setattr(
        nki_explorer.subprocess, "Popen", _explorer_writing_parts(parquet, summary_vector_count=3)
    )
    with pytest.raises(ValueError, match="Vector: 2 rows, Summary says 3"):
        export_parquet(tmp_path, timeout_s=5)
