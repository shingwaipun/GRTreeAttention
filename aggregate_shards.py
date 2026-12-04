#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate Semantic-ID accuracy metrics across evaluation shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


COUNT_KEYS = (
    "valid_samples",
    "no_gt_sid_samples",
    "no_pred_sid_samples",
)
AVERAGE_KEYS = (
    "Pass@1",
    "Pass@32",
    "Recall@32",
    "NDCG@1",
    "NDCG@5",
    "NDCG@10",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate Semantic-ID accuracy metrics across shards."
    )
    parser.add_argument(
        "--base_dir",
        type=Path,
        required=True,
        help="Directory containing shard0, shard1, and other shard result directories.",
    )
    parser.add_argument(
        "--output_file",
        type=Path,
        default=Path("global_aggregated_summary.json"),
        help="Output filename, written inside base_dir unless an absolute path is given.",
    )
    return parser.parse_args()


def load_shard_result(path: Path) -> Dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read shard result {path}: {exc}") from exc

    metrics = data.get("standalone_sid_metrics")
    if not isinstance(metrics, dict):
        raise RuntimeError(f"Missing standalone_sid_metrics in {path}")
    return data


def aggregate_results(
    shard_results: List[Tuple[Path, Dict[str, Any]]],
) -> Tuple[Dict[str, Any], int]:
    aggregated: Dict[str, Any] = {key: 0 for key in COUNT_KEYS}
    weighted_sums = {key: 0.0 for key in AVERAGE_KEYS}
    total_samples = 0

    for path, data in shard_results:
        metrics = data["standalone_sid_metrics"]
        valid_samples = int(metrics.get("valid_samples", 0))

        for key in COUNT_KEYS:
            aggregated[key] += int(metrics.get(key, 0))

        for key in AVERAGE_KEYS:
            if key not in metrics:
                raise RuntimeError(f"Missing accuracy metric {key} in {path}")
            weighted_sums[key] += float(metrics[key]) * valid_samples

        samples = data.get("samples", {})
        if isinstance(samples, (dict, list)):
            total_samples += len(samples)
        else:
            raise RuntimeError(f"Expected samples to be a mapping or list in {path}")

    total_valid_samples = aggregated["valid_samples"]
    for key in AVERAGE_KEYS:
        aggregated[key] = (
            weighted_sums[key] / total_valid_samples
            if total_valid_samples > 0
            else 0.0
        )

    return aggregated, total_samples


def main() -> int:
    args = parse_args()
    base_dir = args.base_dir.resolve()

    if not base_dir.is_dir():
        raise SystemExit(f"Error: Directory does not exist: {base_dir}")

    json_files = sorted(base_dir.glob("shard*/**/test_generated.json"))
    if not json_files:
        raise SystemExit(f"Error: No shard test_generated.json files found in {base_dir}")

    shard_results = [(path, load_shard_result(path)) for path in json_files]
    aggregated_metrics, total_samples = aggregate_results(shard_results)

    print("\n" + "=" * 50)
    print(" AGGREGATED SID ACCURACY METRICS")
    print("=" * 50)
    for key in COUNT_KEYS:
        print(f"  {key}: {aggregated_metrics[key]}")
    for key in AVERAGE_KEYS:
        print(f"  {key}: {aggregated_metrics[key]:.6f}")
    print("=" * 50)

    final_output = {
        "total_shards_aggregated": len(shard_results),
        "total_samples_processed": total_samples,
        "aggregated_standalone_sid_metrics": aggregated_metrics,
    }

    output_path = (
        args.output_file
        if args.output_file.is_absolute()
        else base_dir / args.output_file
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(final_output, handle, indent=2, ensure_ascii=False)

    print(f"\nSaved aggregated accuracy results to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
