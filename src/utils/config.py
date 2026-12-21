"""
AdaptGuard AI — Config Loader
Loads and validates the YAML config file.
"""

import logging
from pathlib import Path
from typing import Any
import yaml

_log = logging.getLogger("utils.config")

_DEFAULT_CONFIG_PATH = Path(__file__).parents[2] / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """
    Load project configuration from YAML.

    Args:
        path: Path to config.yaml. Defaults to configs/config.yaml.

    Returns:
        Dictionary with configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    return cfg


def get(cfg: dict, *keys: str, default: Any = None) -> Any:
    """
    Safely navigate nested config dict.

    Example:
        val = get(cfg, "drift", "adwin", "delta", default=0.002)
    """
    result = cfg
    for key in keys:
        if isinstance(result, dict) and key in result:
            result = result[key]
        else:
            return default
    return result


def validate_severity_config(cfg: dict) -> list[str]:
    """
    Validate the ``severity`` section of the config dict.

    Does NOT raise — returns a list of warning strings so callers
    can decide how to surface them. An empty list means no issues.

    Checks:
        - All threshold values are non-negative floats.
        - Composite weights sum approximately to 1.0.
        - PSI thresholds are in ascending order.
        - Error thresholds are in ascending order.

    Args:
        cfg: Full project config dict (from load_config()).

    Returns:
        List of human-readable warning strings (empty if valid).
    """
    warnings: list[str] = []
    s = cfg.get("severity", {})
    if not s:
        return warnings  # section absent — defaults will be used, nothing to validate

    # --- Weight sum ---
    weight_keys = [
        "weight_psi", "weight_error_rate", "weight_adwin",
        "weight_pred", "weight_ph", "weight_trend",
    ]
    present_weights = {k: s[k] for k in weight_keys if k in s}
    if len(present_weights) == len(weight_keys):
        total = sum(present_weights.values())
        if abs(total - 1.0) > 0.01:
            warnings.append(
                f"severity: composite weights sum to {total:.4f} (expected 1.0 ±0.01). "
                f"Weights: {present_weights}"
            )

    # --- Non-negative thresholds ---
    threshold_keys = [
        "psi_low", "psi_medium", "psi_high", "psi_critical",
        "error_low", "error_medium", "error_high", "error_critical",
        "trend_threshold", "pred_shift_medium", "pred_shift_high",
        "pred_entropy_medium", "pred_entropy_high",
    ]
    for k in threshold_keys:
        v = s.get(k)
        if v is not None and (not isinstance(v, (int, float)) or v < 0):
            warnings.append(f"severity.{k}={v!r} — expected a non-negative number.")

    # --- Ascending order checks ---
    psi_order = [
        ("psi_low", s.get("psi_low", 0.10)),
        ("psi_medium", s.get("psi_medium", 0.15)),
        ("psi_high", s.get("psi_high", 0.20)),
        ("psi_critical", s.get("psi_critical", 0.30)),
    ]
    for (n1, v1), (n2, v2) in zip(psi_order, psi_order[1:]):
        if v1 >= v2:
            warnings.append(
                f"severity: {n1}={v1} >= {n2}={v2} — PSI thresholds must be ascending."
            )

    err_order = [
        ("error_low", s.get("error_low", 0.01)),
        ("error_medium", s.get("error_medium", 0.03)),
        ("error_high", s.get("error_high", 0.05)),
        ("error_critical", s.get("error_critical", 0.10)),
    ]
    for (n1, v1), (n2, v2) in zip(err_order, err_order[1:]):
        if v1 >= v2:
            warnings.append(
                f"severity: {n1}={v1} >= {n2}={v2} — error thresholds must be ascending."
            )

    for w in warnings:
        _log.warning("[Config] %s", w)

    return warnings


def validate_persistence_config(cfg: dict) -> list[str]:
    """
    Validate the ``persistence`` section of the config dict.

    Does NOT raise — returns a list of warning strings.

    Checks:
        - window sizes are positive integers.
        - min_consecutive values are >= 1.
        - min_fraction values are in (0, 1].

    Args:
        cfg: Full project config dict (from load_config()).

    Returns:
        List of human-readable warning strings (empty if valid).
    """
    warnings: list[str] = []
    p = cfg.get("persistence", {})
    if not p:
        return warnings

    int_keys = [
        "data_window", "data_min_consecutive",
        "pred_window", "pred_min_consecutive",
        "perf_window", "perf_min_consecutive",
    ]
    frac_keys = ["data_min_fraction", "pred_min_fraction", "perf_min_fraction"]

    for k in int_keys:
        v = p.get(k)
        if v is not None:
            if not isinstance(v, int) or v < 1:
                warnings.append(
                    f"persistence.{k}={v!r} — expected a positive integer."
                )

    for k in frac_keys:
        v = p.get(k)
        if v is not None:
            if not isinstance(v, (int, float)) or not (0 < v <= 1.0):
                warnings.append(
                    f"persistence.{k}={v!r} — expected a float in (0, 1]."
                )

    for w in warnings:
        _log.warning("[Config] %s", w)

    return warnings


def validate_prediction_monitor_config(cfg: dict) -> list[str]:
    """
    Validate the ``prediction_monitor`` section of the config dict.

    Does NOT raise — returns a list of warning strings.

    Args:
        cfg: Full project config dict (from load_config()).

    Returns:
        List of human-readable warning strings (empty if valid).
    """
    warnings: list[str] = []
    pm = cfg.get("prediction_monitor", {})
    if not pm:
        return warnings

    pos_int_keys = ["window_size", "reference_size"]
    pos_float_keys = [
        "mean_shift_threshold", "entropy_delta_thresh",
        "ks_alpha", "low_conf_threshold",
    ]
    bound_keys = ["low_conf_low", "low_conf_high"]  # must be in [0, 1]

    for k in pos_int_keys:
        v = pm.get(k)
        if v is not None and (not isinstance(v, int) or v < 1):
            warnings.append(
                f"prediction_monitor.{k}={v!r} — expected a positive integer."
            )

    for k in pos_float_keys:
        v = pm.get(k)
        if v is not None and (not isinstance(v, (int, float)) or v <= 0):
            warnings.append(
                f"prediction_monitor.{k}={v!r} — expected a positive number."
            )

    for k in bound_keys:
        v = pm.get(k)
        if v is not None and (not isinstance(v, (int, float)) or not (0.0 <= v <= 1.0)):
            warnings.append(
                f"prediction_monitor.{k}={v!r} — expected a float in [0, 1]."
            )

    low  = pm.get("low_conf_low",  0.30)
    high = pm.get("low_conf_high", 0.70)
    if isinstance(low, (int, float)) and isinstance(high, (int, float)) and low >= high:
        warnings.append(
            f"prediction_monitor: low_conf_low={low} >= low_conf_high={high} — "
            f"low bound must be strictly less than high bound."
        )

    for w in warnings:
        _log.warning("[Config] %s", w)

    return warnings


def validate_data_quality_config(cfg: dict) -> list[str]:
    """
    Validate the ``data_quality`` section of the config dict.

    Does NOT raise — returns a list of warning strings.

    Checks:
        - missing_frac_threshold is a float in (0, 1].
        - amount_ceiling is a positive float.
        - fraud_rate_low and fraud_rate_high are floats in [0, 1] with low < high.
        - rolling_fraud_window and batch_size are positive integers.

    Args:
        cfg: Full project config dict (from load_config()).

    Returns:
        List of human-readable warning strings (empty if valid).
    """
    warnings: list[str] = []
    dq = cfg.get("data_quality", {})
    if not dq:
        return warnings

    # missing_frac_threshold
    m_frac = dq.get("missing_frac_threshold")
    if m_frac is not None:
        if not isinstance(m_frac, (int, float)) or not (0 < m_frac <= 1.0):
            warnings.append(f"data_quality.missing_frac_threshold={m_frac!r} — expected a float in (0, 1].")

    # amount_ceiling
    ceiling = dq.get("amount_ceiling")
    if ceiling is not None:
        if not isinstance(ceiling, (int, float)) or ceiling <= 0:
            warnings.append(f"data_quality.amount_ceiling={ceiling!r} — expected a positive number.")

    # fraud rates
    r_low = dq.get("fraud_rate_low")
    if r_low is not None:
        if not isinstance(r_low, (int, float)) or not (0.0 <= r_low <= 1.0):
            warnings.append(f"data_quality.fraud_rate_low={r_low!r} — expected a float in [0, 1].")

    r_high = dq.get("fraud_rate_high")
    if r_high is not None:
        if not isinstance(r_high, (int, float)) or not (0.0 <= r_high <= 1.0):
            warnings.append(f"data_quality.fraud_rate_high={r_high!r} — expected a float in [0, 1].")

    if (
        isinstance(r_low, (int, float))
        and isinstance(r_high, (int, float))
        and r_low >= r_high
    ):
        warnings.append(
            f"data_quality: fraud_rate_low={r_low} >= fraud_rate_high={r_high} — "
            f"low bound must be strictly less than high bound."
        )

    # integer window and batch size
    int_keys = ["rolling_fraud_window", "batch_size"]
    for k in int_keys:
        v = dq.get(k)
        if v is not None:
            if not isinstance(v, int) or v < 1:
                warnings.append(f"data_quality.{k}={v!r} — expected a positive integer.")

    for w in warnings:
        _log.warning("[Config] %s", w)

    return warnings


def validate_all_drift_config(cfg: dict) -> dict[str, list[str]]:
    """
    Run all Phase-A drift config validators and return a combined report.

    Args:
        cfg: Full project config dict (from load_config()).

    Returns:
        Dict mapping section name to list of warning strings.
        Example: {"severity": [], "persistence": [], "prediction_monitor": []}
    """
    return {
        "severity":           validate_severity_config(cfg),
        "persistence":        validate_persistence_config(cfg),
        "prediction_monitor": validate_prediction_monitor_config(cfg),
        "data_quality":       validate_data_quality_config(cfg),
    }

