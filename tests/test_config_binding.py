"""
Unit tests -- Config-binding (from_config) for all Phase A modules.
Verifies that SeverityEstimator, PersistenceChecker, and PredictionDriftMonitor
correctly load parameters from config dicts.

Phase A extended tests cover:
  1. Config value loaded correctly (from_config)
  2. Severity uses configured values
  3. Persistence uses configured values
  4. Prediction drift uses configured values
  5. Missing configuration falls back to existing defaults
  6. Existing behaviour remains unchanged
  7. Invalid configuration is handled appropriately
  8. Drift orchestrator correctly passes configuration (integration)
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.drift.severity import SeverityEstimator
from src.drift.persistence import PersistenceChecker
from src.drift.prediction_monitor import PredictionDriftMonitor


# ============================================================
# SeverityEstimator.from_config
# ============================================================

class TestSeverityEstimatorFromConfig:
    def _make_cfg(self, **overrides):
        defaults = {
            "psi_low": 0.10, "psi_medium": 0.15, "psi_high": 0.20, "psi_critical": 0.30,
            "error_low": 0.01, "error_medium": 0.03, "error_high": 0.05, "error_critical": 0.10,
            "trend_threshold": 0.02,
            "pred_shift_medium": 0.06, "pred_shift_high": 0.10,
            "pred_entropy_medium": 0.12, "pred_entropy_high": 0.20,
            "weight_psi": 0.27, "weight_error_rate": 0.27, "weight_adwin": 0.18,
            "weight_pred": 0.13, "weight_ph": 0.10, "weight_trend": 0.05,
        }
        defaults.update(overrides)
        return {"severity": defaults}

    def test_from_config_loads_psi_thresholds(self):
        cfg = self._make_cfg(psi_low=0.05, psi_critical=0.50)
        estimator = SeverityEstimator.from_config(cfg)
        assert estimator.psi_low      == pytest.approx(0.05)
        assert estimator.psi_critical == pytest.approx(0.50)

    def test_from_config_loads_error_thresholds(self):
        cfg = self._make_cfg(error_medium=0.05)
        estimator = SeverityEstimator.from_config(cfg)
        assert estimator.error_medium == pytest.approx(0.05)

    def test_from_config_loads_weights(self):
        cfg = self._make_cfg(
            weight_psi=0.30, weight_error_rate=0.25, weight_adwin=0.20,
            weight_pred=0.12, weight_ph=0.08, weight_trend=0.05,
        )
        estimator = SeverityEstimator.from_config(cfg)
        assert estimator.weight_psi   == pytest.approx(0.30)
        assert estimator.weight_adwin == pytest.approx(0.20)

    def test_from_config_empty_uses_defaults(self):
        estimator = SeverityEstimator.from_config({})
        assert estimator.psi_low    == pytest.approx(0.10)
        assert estimator.weight_psi == pytest.approx(0.27)

    def test_from_config_partial_uses_defaults_for_rest(self):
        cfg = {"severity": {"psi_high": 0.25}}
        estimator = SeverityEstimator.from_config(cfg)
        assert estimator.psi_high == pytest.approx(0.25)
        assert estimator.psi_low  == pytest.approx(0.10)

    def test_direct_init_unchanged(self):
        estimator = SeverityEstimator(psi_low=0.08, psi_medium=0.12, weight_adwin=0.25)
        assert estimator.psi_low      == pytest.approx(0.08)
        assert estimator.weight_adwin == pytest.approx(0.25)

    def test_weights_used_in_score_computation(self):
        from src.drift.data_monitor import DataDriftResult
        import pandas as pd

        est_adwin = SeverityEstimator.from_config({"severity": {
            "weight_psi": 0.10, "weight_error_rate": 0.10,
            "weight_adwin": 0.60, "weight_pred": 0.10,
            "weight_ph": 0.05, "weight_trend": 0.05,
        }})
        est_psi = SeverityEstimator.from_config({"severity": {
            "weight_psi": 0.60, "weight_error_rate": 0.10,
            "weight_adwin": 0.10, "weight_pred": 0.10,
            "weight_ph": 0.05, "weight_trend": 0.05,
        }})
        data_result = DataDriftResult(
            timestamp=pd.Timestamp.now(),
            psi_scores={"A": 0.35},
            max_psi=0.35,
            drift_detected=True,
        )
        a_psi   = est_psi.assess(data_result=data_result, perf_result=None)
        a_adwin = est_adwin.assess(data_result=data_result, perf_result=None)
        assert a_psi.score >= a_adwin.score


# ============================================================
# PersistenceChecker.from_config
# ============================================================

class TestPersistenceCheckerFromConfig:
    def test_from_config_loads_data_window(self):
        cfg = {"persistence": {"data_window": 10, "data_min_consecutive": 3}}
        checker = PersistenceChecker.from_config(cfg)
        assert checker._data.window          == 10
        assert checker._data.min_consecutive == 3

    def test_from_config_loads_pred_window(self):
        cfg = {"persistence": {"pred_window": 8, "pred_min_fraction": 0.50}}
        checker = PersistenceChecker.from_config(cfg)
        assert checker._pred.window       == 8
        assert checker._pred.min_fraction == pytest.approx(0.50)

    def test_from_config_loads_perf_window(self):
        cfg = {"persistence": {"perf_window": 5, "perf_min_consecutive": 2}}
        checker = PersistenceChecker.from_config(cfg)
        assert checker._perf.window          == 5
        assert checker._perf.min_consecutive == 2

    def test_from_config_empty_uses_defaults(self):
        checker = PersistenceChecker.from_config({})
        assert checker._data.window == 5
        assert checker._perf.window == 3

    def test_from_config_partial_uses_defaults(self):
        cfg = {"persistence": {"data_window": 7}}
        checker = PersistenceChecker.from_config(cfg)
        assert checker._data.window == 7
        assert checker._pred.window == 5


# ============================================================
# PredictionDriftMonitor.from_config
# ============================================================

class TestPredictionDriftMonitorFromConfig:
    def test_from_config_loads_window_sizes(self):
        cfg = {"prediction_monitor": {"window_size": 200, "reference_size": 500}}
        monitor = PredictionDriftMonitor.from_config(cfg)
        assert monitor.window_size    == 200
        assert monitor.reference_size == 500

    def test_from_config_loads_thresholds(self):
        cfg = {"prediction_monitor": {
            "mean_shift_threshold": 0.12,
            "entropy_delta_thresh": 0.20,
            "low_conf_threshold":   0.35,
        }}
        monitor = PredictionDriftMonitor.from_config(cfg)
        assert monitor.mean_shift_threshold == pytest.approx(0.12)
        assert monitor.entropy_delta_thresh == pytest.approx(0.20)
        assert monitor.low_conf_threshold   == pytest.approx(0.35)

    def test_from_config_empty_uses_defaults(self):
        monitor = PredictionDriftMonitor.from_config({})
        assert monitor.window_size          == 500
        assert monitor.reference_size       == 1000
        assert monitor.mean_shift_threshold == pytest.approx(0.08)

    def test_direct_init_unchanged(self):
        monitor = PredictionDriftMonitor(window_size=300, reference_size=600)
        assert monitor.window_size    == 300
        assert monitor.reference_size == 600


# ============================================================
# INTEGRATION -- Real config.yaml loads correctly into components
# ============================================================

class TestRealConfigYamlIntegration:
    @pytest.fixture
    def real_cfg(self):
        from src.utils.config import load_config
        return load_config()

    def test_config_yaml_loads_without_error(self, real_cfg):
        assert isinstance(real_cfg, dict) and len(real_cfg) > 0

    def test_severity_section_present_in_real_config(self, real_cfg):
        assert "severity" in real_cfg

    def test_persistence_section_present_in_real_config(self, real_cfg):
        assert "persistence" in real_cfg

    def test_prediction_monitor_section_present_in_real_config(self, real_cfg):
        assert "prediction_monitor" in real_cfg

    def test_severity_estimator_from_real_config(self, real_cfg):
        estimator = SeverityEstimator.from_config(real_cfg)
        s = real_cfg["severity"]
        assert estimator.psi_low      == pytest.approx(s["psi_low"])
        assert estimator.psi_critical == pytest.approx(s["psi_critical"])
        assert estimator.weight_psi   == pytest.approx(s["weight_psi"])
        assert estimator.weight_adwin == pytest.approx(s["weight_adwin"])

    def test_persistence_checker_from_real_config(self, real_cfg):
        checker = PersistenceChecker.from_config(real_cfg)
        p = real_cfg["persistence"]
        assert checker._data.window          == p["data_window"]
        assert checker._data.min_consecutive == p["data_min_consecutive"]
        assert checker._pred.window          == p["pred_window"]
        assert checker._perf.window          == p["perf_window"]

    def test_prediction_monitor_from_real_config(self, real_cfg):
        monitor = PredictionDriftMonitor.from_config(real_cfg)
        pm = real_cfg["prediction_monitor"]
        assert monitor.window_size          == pm["window_size"]
        assert monitor.reference_size       == pm["reference_size"]
        assert monitor.mean_shift_threshold == pytest.approx(pm["mean_shift_threshold"])
        assert monitor.ks_alpha             == pytest.approx(pm["ks_alpha"])

    def test_real_config_passes_severity_validation(self, real_cfg):
        from src.utils.config import validate_severity_config
        assert validate_severity_config(real_cfg) == []

    def test_real_config_passes_persistence_validation(self, real_cfg):
        from src.utils.config import validate_persistence_config
        assert validate_persistence_config(real_cfg) == []

    def test_real_config_passes_prediction_monitor_validation(self, real_cfg):
        from src.utils.config import validate_prediction_monitor_config
        assert validate_prediction_monitor_config(real_cfg) == []


# ============================================================
# Drift Orchestrator -- correctly passes config to sub-components
# ============================================================

class TestOrchestratorConfigBinding:
    @pytest.fixture
    def custom_cfg(self):
        from src.utils.config import load_config
        cfg = load_config()
        cfg["severity"]["psi_low"] = 0.07
        cfg["persistence"]["data_window"] = 8
        cfg["prediction_monitor"]["window_size"] = 300
        cfg["prediction_monitor"]["reference_size"] = 600
        return cfg

    @pytest.fixture
    def reference_df(self):
        import numpy as np
        import pandas as pd
        np.random.seed(99)
        n = 100
        return pd.DataFrame({
            "TX_AMOUNT":      np.random.uniform(5, 200, n),
            "TX_HOUR":        np.random.randint(0, 24, n),
            "TX_DAY_OF_WEEK": np.random.randint(0, 7, n),
            "TX_IS_WEEKEND":  np.random.randint(0, 2, n),
            "TX_AMOUNT_LOG":  np.log1p(np.random.uniform(5, 200, n)),
        })

    @pytest.fixture
    def feature_cols(self):
        return ["TX_AMOUNT", "TX_HOUR", "TX_DAY_OF_WEEK", "TX_IS_WEEKEND", "TX_AMOUNT_LOG"]

    def test_orchestrator_uses_custom_severity_config(self, custom_cfg, reference_df, feature_cols):
        from src.drift.monitor import DriftOrchestrator
        orch = DriftOrchestrator(feature_cols=feature_cols, reference_df=reference_df, cfg=custom_cfg)
        assert orch.severity_est.psi_low == pytest.approx(0.07)

    def test_orchestrator_uses_custom_persistence_config(self, custom_cfg, reference_df, feature_cols):
        from src.drift.monitor import DriftOrchestrator
        orch = DriftOrchestrator(feature_cols=feature_cols, reference_df=reference_df, cfg=custom_cfg)
        assert orch.persistence._data.window == 8

    def test_orchestrator_uses_custom_pred_monitor_config(self, custom_cfg, reference_df, feature_cols):
        from src.drift.monitor import DriftOrchestrator
        orch = DriftOrchestrator(feature_cols=feature_cols, reference_df=reference_df, cfg=custom_cfg)
        assert orch.pred_monitor.window_size    == 300
        assert orch.pred_monitor.reference_size == 600

    def test_orchestrator_defaults_when_no_cfg_passed(self, reference_df, feature_cols):
        from src.drift.monitor import DriftOrchestrator
        orch = DriftOrchestrator(feature_cols=feature_cols, reference_df=reference_df, cfg=None)
        assert orch.severity_est is not None
        assert orch.persistence  is not None
        assert orch.pred_monitor is not None


# ============================================================
# Invalid configuration -- validators return warnings (not raise)
# ============================================================

class TestInvalidConfigHandling:
    def test_severity_negative_threshold_is_warned(self):
        from src.utils.config import validate_severity_config
        assert any("psi_low" in w for w in validate_severity_config({"severity": {"psi_low": -0.05}}))

    def test_severity_inverted_psi_thresholds_warned(self):
        from src.utils.config import validate_severity_config
        cfg = {"severity": {"psi_low": 0.20, "psi_medium": 0.10, "psi_high": 0.30, "psi_critical": 0.40}}
        assert any("ascending" in w for w in validate_severity_config(cfg))

    def test_severity_inverted_error_thresholds_warned(self):
        from src.utils.config import validate_severity_config
        cfg = {"severity": {"error_low": 0.05, "error_medium": 0.03, "error_high": 0.07, "error_critical": 0.10}}
        assert any("ascending" in w for w in validate_severity_config(cfg))

    def test_severity_bad_weight_sum_warned(self):
        from src.utils.config import validate_severity_config
        cfg = {"severity": {
            "weight_psi": 0.10, "weight_error_rate": 0.10, "weight_adwin": 0.10,
            "weight_pred": 0.10, "weight_ph": 0.05, "weight_trend": 0.05,
        }}
        assert any("weights sum" in w for w in validate_severity_config(cfg))

    def test_severity_valid_config_no_warnings(self):
        from src.utils.config import validate_severity_config
        cfg = {"severity": {
            "psi_low": 0.10, "psi_medium": 0.15, "psi_high": 0.20, "psi_critical": 0.30,
            "error_low": 0.01, "error_medium": 0.03, "error_high": 0.05, "error_critical": 0.10,
            "weight_psi": 0.27, "weight_error_rate": 0.27, "weight_adwin": 0.18,
            "weight_pred": 0.13, "weight_ph": 0.10, "weight_trend": 0.05,
        }}
        assert validate_severity_config(cfg) == []

    def test_persistence_non_positive_window_warned(self):
        from src.utils.config import validate_persistence_config
        assert any("data_window" in w for w in validate_persistence_config({"persistence": {"data_window": 0}}))

    def test_persistence_fraction_out_of_range_warned(self):
        from src.utils.config import validate_persistence_config
        assert any("data_min_fraction" in w for w in validate_persistence_config({"persistence": {"data_min_fraction": 1.5}}))

    def test_persistence_valid_config_no_warnings(self):
        from src.utils.config import validate_persistence_config
        cfg = {"persistence": {
            "data_window": 5, "data_min_consecutive": 2, "data_min_fraction": 0.40,
            "pred_window": 5, "pred_min_consecutive": 2, "pred_min_fraction": 0.40,
            "perf_window": 3, "perf_min_consecutive": 1, "perf_min_fraction": 0.33,
        }}
        assert validate_persistence_config(cfg) == []

    def test_prediction_monitor_inverted_bounds_warned(self):
        from src.utils.config import validate_prediction_monitor_config
        cfg = {"prediction_monitor": {"low_conf_low": 0.70, "low_conf_high": 0.30}}
        assert any("low bound" in w for w in validate_prediction_monitor_config(cfg))

    def test_prediction_monitor_negative_threshold_warned(self):
        from src.utils.config import validate_prediction_monitor_config
        cfg = {"prediction_monitor": {"mean_shift_threshold": -0.05}}
        assert any("mean_shift_threshold" in w for w in validate_prediction_monitor_config(cfg))

    def test_prediction_monitor_valid_config_no_warnings(self):
        from src.utils.config import validate_prediction_monitor_config
        cfg = {"prediction_monitor": {
            "window_size": 500, "reference_size": 1000,
            "mean_shift_threshold": 0.08, "entropy_delta_thresh": 0.15,
            "ks_alpha": 0.05, "low_conf_low": 0.30, "low_conf_high": 0.70,
            "low_conf_threshold": 0.40,
        }}
        assert validate_prediction_monitor_config(cfg) == []

    def test_empty_config_no_warnings_for_any_section(self):
        from src.utils.config import validate_all_drift_config
        report = validate_all_drift_config({})
        assert report["severity"] == []
        assert report["persistence"] == []
        assert report["prediction_monitor"] == []

    def test_validators_do_not_raise_on_empty_sections(self):
        from src.utils.config import validate_all_drift_config
        try:
            validate_all_drift_config({"severity": {}, "persistence": {}, "prediction_monitor": {}})
        except Exception as exc:
            pytest.fail(f"validate_all_drift_config raised on empty sections: {exc}")


# ============================================================
# Backward-compatibility defaults -- existing behaviour unchanged
# ============================================================

class TestBackwardCompatDefaults:
    def test_severity_default_psi_thresholds(self):
        d = SeverityEstimator()
        c = SeverityEstimator.from_config({})
        assert d.psi_low == c.psi_low and d.psi_medium == c.psi_medium
        assert d.psi_high == c.psi_high and d.psi_critical == c.psi_critical

    def test_severity_default_weights(self):
        d = SeverityEstimator()
        c = SeverityEstimator.from_config({})
        assert d.weight_psi == c.weight_psi
        assert d.weight_error_rate == c.weight_error_rate
        assert d.weight_adwin == c.weight_adwin
        assert d.weight_pred == c.weight_pred
        assert d.weight_ph == c.weight_ph
        assert d.weight_trend == c.weight_trend

    def test_persistence_default_windows(self):
        d = PersistenceChecker()
        c = PersistenceChecker.from_config({})
        assert d._data.window == c._data.window
        assert d._data.min_consecutive == c._data.min_consecutive
        assert d._data.min_fraction == pytest.approx(c._data.min_fraction)
        assert d._pred.window == c._pred.window
        assert d._perf.window == c._perf.window

    def test_prediction_monitor_defaults(self):
        d = PredictionDriftMonitor()
        c = PredictionDriftMonitor.from_config({})
        assert d.window_size          == c.window_size
        assert d.reference_size       == c.reference_size
        assert d.mean_shift_threshold == pytest.approx(c.mean_shift_threshold)
        assert d.entropy_delta_thresh == pytest.approx(c.entropy_delta_thresh)
        assert d.ks_alpha             == pytest.approx(c.ks_alpha)
        assert d.low_conf_low         == pytest.approx(c.low_conf_low)
        assert d.low_conf_high        == pytest.approx(c.low_conf_high)
        assert d.low_conf_threshold   == pytest.approx(c.low_conf_threshold)

    def test_severity_produces_same_assessment_with_no_signals(self):
        d = SeverityEstimator()
        c = SeverityEstimator.from_config({})
        a1 = d.assess(data_result=None, perf_result=None)
        a2 = c.assess(data_result=None, perf_result=None)
        assert a1.level == a2.level
        assert a1.score == pytest.approx(a2.score)


# ============================================================
# validate_all_drift_config -- combined validator
# ============================================================

class TestValidateAllDriftConfig:
    def test_returns_all_three_sections(self):
        from src.utils.config import validate_all_drift_config
        report = validate_all_drift_config({})
        assert "severity" in report and "persistence" in report and "prediction_monitor" in report

    def test_real_config_all_clean(self):
        from src.utils.config import load_config, validate_all_drift_config
        cfg = load_config()
        report = validate_all_drift_config(cfg)
        for section, warns in report.items():
            assert warns == [], f"config.yaml [{section}] has validation warnings: {warns}"
