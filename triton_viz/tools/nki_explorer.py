"""Shared Neuron Explorer export helpers for auditable NKI experiments.

The Explorer of aws-neuronx-tools 2.34 (the Trn2 host) writes large tables as numbered parts,
``Instruction_0.parquet`` instead of ``Instruction.parquet``; the number is a writer id, not an order.
It prints ``DONE_MARKER`` once everything is written and then keeps running. The readers of this
package read whole tables, so the parts of ``MERGED_TABLES`` are merged into ``<table>.parquet``
and the merged Instruction table is checked against the instruction counts of the Summary table.
An Explorer that writes whole tables (the Inf2 host) is handled as before.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

REQUIRED_MAPPING_TABLES = ("Instruction.parquet", "ActiveTime.parquet")
MERGED_TABLES = ("Instruction", "Flow")
PART = re.compile(r"(?P<table>.+)_(?P<part>\d+)\.parquet")
DONE_MARKER = "viewable as Parquet files"
ENGINE_COUNTS = {
    "Tensor": "tensor_engine_instruction_count",
    "Vector": "vector_engine_instruction_count",
    "Scalar": "scalar_engine_instruction_count",
    "GpSimd": "gpsimd_engine_instruction_count",
}


def _required_tables_ready(parquet_dir: Path) -> bool:
    return all(
        (parquet_dir / name).is_file() and (parquet_dir / name).stat().st_size > 0
        for name in REQUIRED_MAPPING_TABLES
    )


def _parts(parquet_dir: Path, table: str) -> list[Path]:
    whole = parquet_dir / f"{table}.parquet"
    if whole.is_file():
        return [whole]
    return sorted(
        (p for p in parquet_dir.glob(f"{table}_*.parquet")
         if (m := PART.fullmatch(p.name)) and m["table"] == table),
        key=lambda p: int(PART.fullmatch(p.name)["part"]),
    )


def merge_parts(parquet_dir: Path) -> None:
    """Write ``<table>.parquet`` from numbered parts; a whole table already present is kept."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    for table in MERGED_TABLES:
        whole = parquet_dir / f"{table}.parquet"
        parts = _parts(parquet_dir, table)
        if whole.is_file() or not parts:
            continue
        merged = pa.concat_tables(
            [pq.read_table(p) for p in parts], promote_options="default"
        )
        if "start_ts" in merged.column_names:
            merged = merged.sort_by([("start_ts", "ascending")])
        temporary = parquet_dir / f".{table}.parquet.tmp"
        pq.write_table(merged, temporary)
        os.replace(temporary, whole)
    summary_path = parquet_dir / "Summary.parquet"
    instruction_path = parquet_dir / "Instruction.parquet"
    if not (summary_path.is_file() and instruction_path.is_file()):
        return
    summary = pq.read_table(summary_path).to_pylist()[0]
    engines = (
        pq.read_table(instruction_path, columns=["engine"]).column("engine").to_pylist()
    )
    wrong = [
        f"{engine}: {engines.count(engine)} rows, Summary says {summary[key]}"
        for engine, key in ENGINE_COUNTS.items()
        if summary.get(key) is not None and engines.count(engine) != summary[key]
    ]
    if wrong:
        raise ValueError("incomplete Explorer Instruction table: " + "; ".join(wrong))


def export_parquet(hardware_dir: Path, timeout_s: float = 45.0) -> Path:
    """Export Explorer parquet without waiting on its known post-flush hang."""
    parquet_dir = hardware_dir / "explorer_parquet"
    if _required_tables_ready(parquet_dir):
        return parquet_dir
    if parquet_dir.exists():
        shutil.rmtree(parquet_dir)

    command = [
        "neuron-explorer",
        "view",
        "-n",
        str(hardware_dir / "file.neff"),
        "-s",
        str(hardware_dir / "profile.ntff"),
        "--output-format",
        "parquet",
        "--output-file",
        str(parquet_dir),
        "--disable-ui",
        "--ignore-event-trace",
    ]
    stdout_path = hardware_dir / "explorer_parquet_stdout.txt"
    stderr_path = hardware_dir / "explorer_parquet_stderr.txt"

    def output() -> tuple[str, str]:
        return (
            stdout_path.read_text(errors="replace") if stdout_path.is_file() else "",
            stderr_path.read_text(errors="replace") if stderr_path.is_file() else "",
        )

    done = False
    with open(stdout_path, "w") as out, open(stderr_path, "w") as err:
        process = subprocess.Popen(
            command, cwd=hardware_dir, stdout=out, stderr=err, text=True
        )
        deadline = time.monotonic() + timeout_s
        ready_since: float | None = None
        try:
            while time.monotonic() < deadline:
                if DONE_MARKER in output()[0]:
                    done = True
                    break
                ready = _required_tables_ready(parquet_dir)
                if ready:
                    ready_since = ready_since or time.monotonic()
                    if time.monotonic() - ready_since >= 2.0:
                        done = True
                        break
                returncode = process.poll()
                if returncode is not None:
                    done = returncode == 0 and (ready or DONE_MARKER in output()[0])
                    if not done:
                        stdout, stderr = output()
                        raise RuntimeError(
                            f"neuron-explorer failed ({returncode}): "
                            f"stdout={stdout!r} stderr={stderr!r}"
                        )
                    break
                time.sleep(0.25)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

    stdout, stderr = output()
    if done:
        merge_parts(parquet_dir)
    if not _required_tables_ready(parquet_dir):
        raise TimeoutError(
            f"Explorer parquet incomplete after {timeout_s}s: "
            f"stdout={stdout!r} stderr={stderr!r}"
        )
    return parquet_dir
