"""
Verified artifact & configuration loader for the AdaptGuard AI dashboard.
Reads only persisted CSV/JSON/YAML outputs — never fabricates metrics or histories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUITES: dict[str, Path] = {
    "bench_v3_20261207": PROJECT_ROOT / "results" / "bench_v3_20261207",
    "bench_v2_20261204": PROJECT_ROOT / "results" / "bench_v2_20261204",
    "bench_20261204": PROJECT_ROOT / "results",
}


def load_project_config() -> dict[str, Any]:
    """Load configs/config.yaml safely."""
    cfg_path = PROJECT_ROOT / "configs" / "config.yaml"
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_available_suites() -> list[str]:
    """Return suite keys whose directory and cross_experiment_summary.csv exist."""
    available: list[str] = []
    for key, path in SUITES.items():
        if (path / "cross_experiment_summary.csv").exists():
            available.append(key)
    return available


def _read_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _read_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_suite_bundle(suite_id: str) -> dict[str, Any]:
    """Load verified summary tables and metadata for a benchmark suite."""
    base = SUITES.get(suite_id, SUITES["bench_v3_20261207"])
    comparisons = sorted(
        p.stem.replace("_comparison", "")
        for p in base.glob("*_comparison.json")
    )
    return {
        "suite_id": suite_id,
        "path": str(base),
        "cross_summary": _read_csv(base / "cross_experiment_summary.csv"),
        "effect_sizes": _read_csv(base / "effect_size_table.csv"),
        "timeline_summary": _read_csv(base / "timeline_summary.csv"),
        "cost_summary": _read_csv(base / "cost_summary.csv"),
        "adaptation_freq": _read_csv(base / "adaptation_frequency_table.csv"),
        "ablation": _read_csv(base / "ablation_table.csv"),
        "e6_safety": _read_json(base / "e6_safety_summary.json"),
        "metadata": _read_json(base / "reproducibility_metadata.json"),
        "comparisons": comparisons,
    }


def load_comparison_json(suite_id: str, experiment_name: str) -> Optional[dict[str, Any]]:
    """Load an individual *_comparison.json file safely."""
    base = SUITES.get(suite_id, SUITES["bench_v3_20261207"])
    return _read_json(base / f"{experiment_name}_comparison.json")


def load_e7_registry_records() -> list[dict[str, Any]]:
    """Load persisted ModelRegistry version records for E7 (bench_v3_20261207)."""
    idx_path = (
        PROJECT_ROOT
        / "models"
        / "e7_concept_drift_adaptguard_bench_v3_20261207"
        / "registry_index.json"
    )
    data = _read_json(idx_path)
    if not data or "records" not in data:
        return []
    records = [rec for _, rec in sorted(data["records"].items(), key=lambda kv: int(kv[0]))]
    return records


def load_e7_quality_archive(suite_id: str = "bench_v3_20261207") -> dict[str, dict[str, Any]]:
    """Extract persisted streaming quality_summary blocks from comparison JSONs."""
    base = SUITES.get(suite_id, SUITES["bench_v3_20261207"])
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(base.glob("*_comparison.json")):
        data = _read_json(p)
        if data and isinstance(data.get("quality_summary"), dict):
            exp_name = p.stem.replace("_comparison", "")
            out[exp_name] = data["quality_summary"]
    return out
