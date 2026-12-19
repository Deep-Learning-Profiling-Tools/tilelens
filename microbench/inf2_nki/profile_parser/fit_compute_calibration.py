"""Fit Level-B per-instruction engine cost from an exported microbench CSV.

By default the instruction count of a point is the profiler's engine instruction count. With
``--instruction-count logical`` it is the microbenchmark's declared ``work.logical_instructions``
(the number of source operations it issues). Use that on Trn2: the Explorer of aws-neuronx-tools 2.34
counts 40-60 sequencer bookkeeping rows (semaphores, drains) per engine, and that number varies by
shape, while each logical operation lowers to exactly one compute instruction of the target engine.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from collections import Counter
from pathlib import Path

import numpy as np

FIELDS = [
    "engine",
    "dtype",
    "input_stream_count",
    "startup_ns",
    "ns_per_free_elem",
    "instruction_count_min",
    "instruction_count_max",
    "points",
    "excluded_branch_points",
    "run_ids",
    "source",
]


def fit_rows(path: Path, run_ids: set[str] | None = None, instruction_count: str = "profile") -> list[dict]:
    if instruction_count not in ("profile", "logical"):
        raise ValueError(f"unknown instruction count source: {instruction_count}")
    groups: dict[tuple[str, str, int], list[tuple[int, float, int]]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if run_ids is not None and row.get("run_id") not in run_ids:
                continue
            kind = row.get("kind")
            engine = {"vector_add": "vector", "scalar_exp": "scalar"}.get(kind)
            if not engine or row.get("status") != "ok":
                continue
            try:
                free = int(float(row["work.free_dimension_elements"] or row["spec.f"]))
            except (KeyError, TypeError, ValueError):
                try:
                    free = int(float(row["spec.f"]))
                except (KeyError, TypeError, ValueError):
                    continue
            try:
                streams = int(float(row.get("work.input_stream_count") or 1))
                active_ns = float(row[f"profile.{engine}_engine_active_time"]) * 1e9
                count = int(float(
                    row["work.logical_instructions"] if instruction_count == "logical"
                    else row[f"profile.{engine}_engine_instruction_count"]
                ))
            except (KeyError, TypeError, ValueError):
                continue
            if free > 0 and active_ns > 0 and count > 0:
                groups[(engine, row.get("spec.dtype") or "float32", streams)].append(
                    (free, active_ns / count, count)
                )
    output: list[dict] = []
    for (engine, dtype, streams), points in sorted(groups.items()):
        if len(points) < 2:
            continue
        counts = [point[2] for point in points]
        if run_ids is None and min(counts) != max(counts):
            continue
        count_histogram = Counter(counts)
        stable_count, stable_points = count_histogram.most_common(1)[0]
        # Level B prices one instruction. A minority shape-specific lowering
        # branch belongs to Level A and must not change the per-instruction fit.
        # Require an unambiguous majority and report every excluded point.
        if stable_points * 2 > len(points):
            fit_points = [point for point in points if point[2] == stable_count]
        else:
            # On newer targets/compiler stacks, bookkeeping instructions may
            # vary by shape even when the target engine's per-instruction cost
            # remains stable.  Keep the same mechanism-level fit by selecting
            # the most self-consistent instruction-count branch: the subset
            # whose per-instruction active time is best described by one
            # non-negative affine line.  This uses control data only.
            candidates = []
            for count, _ in count_histogram.items():
                branch = [point for point in points if point[2] == count]
                if len(branch) < 2:
                    continue
                x = np.asarray([point[0] for point in branch], dtype=float)
                y = np.asarray([point[1] for point in branch], dtype=float)
                slope, intercept = np.polyfit(x, y, 1)
                if not all(
                    math.isfinite(value) and value >= 0
                    for value in (intercept, slope)
                ):
                    continue
                rmse = float(np.sqrt(np.square(y - (intercept + slope * x)).mean()))
                candidates.append((rmse, -len(branch), count, branch))
            if not candidates:
                continue
            _, _, stable_count, fit_points = min(candidates)
        if len(fit_points) < 2:
            continue
        slope, intercept = np.polyfit(
            np.asarray([point[0] for point in fit_points], dtype=float),
            np.asarray([point[1] for point in fit_points], dtype=float),
            1,
        )
        if not all(math.isfinite(value) and value >= 0 for value in (intercept, slope)):
            continue
        output.append(
            {
                "engine": engine,
                "dtype": dtype,
                "input_stream_count": streams,
                "startup_ns": intercept,
                "ns_per_free_elem": slope,
                "instruction_count_min": stable_count,
                "instruction_count_max": stable_count,
                "points": len(fit_points),
                "excluded_branch_points": len(points) - len(fit_points),
                "run_ids": ";".join(sorted(run_ids)) if run_ids else "all",
                "source": str(path),
                **({"instruction_count_source": "logical"} if instruction_count == "logical" else {}),
            }
        )
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument(
        "--run-id",
        action="append",
        default=None,
        help="Calibration run ID to include; repeat for multiple intentional inputs.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instruction-count", choices=("profile", "logical"), default="profile",
                        help="Divide engine active time by the profiler's engine instruction count (default) "
                             "or by the microbenchmark's declared logical instructions (Trn2).")
    args = parser.parse_args(argv)
    rows = fit_rows(args.csv, set(args.run_id or ["engine_lowering_sweep"]), args.instruction_count)
    if not rows:
        raise SystemExit("No stable instruction-count compute groups found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=FIELDS + (["instruction_count_source"] if args.instruction_count == "logical" else []))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} compute calibration rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
