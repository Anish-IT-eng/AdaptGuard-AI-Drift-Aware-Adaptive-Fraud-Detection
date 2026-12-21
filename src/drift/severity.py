"""
AdaptGuard AI — Drift Severity Estimator (3-Channel Fusion)
Combines signals from ALL THREE monitoring channels into a single severity level.

  CHANNEL 1 — Data Drift (PSI/KS/MMD):    label-free, immediate
  CHANNEL 2 — Prediction Drift (score distribution): label-free, immediate
  CHANNEL 3 — Performance Drift (ADWIN/PH): label-required, delayed

Severity Levels: NONE → LOW → MEDIUM → HIGH → CRITICAL

IMPORTANT: Exact thresholds must be determined experimentally.
Values here are starting points only and must be calibrated
on the actual dataset before drawing research conclusions.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

from src.drift.data_monitor import DataDriftResult
from src.drift.perf_monitor import PerfDriftResult
from src.drift.prediction_monitor import PredictionDriftResult
from src.drift.persistence import PersistenceState
from src.utils.logger import get_logger

log = get_logger("drift.severity")


class SeverityLevel(IntEnum):
    NONE     = 0
    LOW      = 1
    MEDIUM   = 2
    HIGH     = 3
    CRITICAL = 4

    def __str__(self):
        return self.name


@dataclass
class SeverityAssessment:
    """Full severity assessment from all three monitoring channels."""
    level:              SeverityLevel
    score:              float           # 0.0 – 1.0 composite score

    # Channel 1 — Data drift signals
    adwin_signal:       bool
    ph_signal:          bool
    max_psi:            float
    error_rate:         float
    error_trend:        float
    mmd_score:          Optional[float]
    n_features_alert:   int

    # Channel 2 — Prediction drift signals (new)
    pred_drift_detected:    bool
    pred_mean_shift:        float
    pred_entropy_delta:     float
    pred_low_conf_frac:     float

    # Persistence
    persistence_any:        bool
    persistence_all:        bool

    recommended_action: str
    explanation:        str


class SeverityEstimator:
    """
    Aggregates signals from all THREE drift monitoring channels into a
    calibrated severity assessment.

    CONSTRUCTION:
        Use SeverityEstimator.from_config(cfg) to load thresholds from
        config.yaml (preferred — fully config-driven).
        Direct __init__ with keyword args is supported for backward compat
        and unit tests.

    FUSION LOGIC (conceptual — thresholds calibrated experimentally):

    NONE:     No persistent signal from any channel
    LOW:      1 channel showing mild signal (e.g., PSI elevated only)
    MEDIUM:   2+ channels active OR 1 channel with strong signal
    HIGH:     Performance channel + at least 1 label-free channel both persistent
    CRITICAL: All 3 channels persistent + error rate critically elevated

    The prediction drift channel (channel 2) is weighted LOWER than performance
    drift (ADWIN) because it is a proxy signal — it sees score behaviour change
    but cannot confirm actual errors without labels.
    """

    def __init__(
        self,
        # Channel 1 thresholds — to be calibrated experimentally
        psi_low:       float = 0.10,
        psi_medium:    float = 0.15,
        psi_high:      float = 0.20,
        psi_critical:  float = 0.30,
        error_low:     float = 0.01,
        error_medium:  float = 0.03,
        error_high:    float = 0.05,
        error_critical: float = 0.10,
        trend_threshold: float = 0.02,
        # Channel 2 thresholds — prediction drift
        pred_shift_medium: float = 0.06,
        pred_shift_high:   float = 0.10,
        pred_entropy_medium: float = 0.12,
        pred_entropy_high:   float = 0.20,
        # Composite score weights (must sum to 1.0)
        weight_psi:        float = 0.27,
        weight_error_rate: float = 0.27,
        weight_adwin:      float = 0.18,
        weight_pred:       float = 0.13,
        weight_ph:         float = 0.10,
        weight_trend:      float = 0.05,
    ):
        self.psi_low        = psi_low
        self.psi_medium     = psi_medium
        self.psi_high       = psi_high
        self.psi_critical   = psi_critical
        self.error_low      = error_low
        self.error_medium   = error_medium
        self.error_high     = error_high
        self.error_critical = error_critical
        self.trend_threshold = trend_threshold
        self.pred_shift_medium  = pred_shift_medium
        self.pred_shift_high    = pred_shift_high
        self.pred_entropy_medium = pred_entropy_medium
        self.pred_entropy_high   = pred_entropy_high
        # Composite score weights
        self.weight_psi        = weight_psi
        self.weight_error_rate = weight_error_rate
        self.weight_adwin      = weight_adwin
        self.weight_pred       = weight_pred
        self.weight_ph         = weight_ph
        self.weight_trend      = weight_trend

    @classmethod
    def from_config(cls, cfg: dict) -> "SeverityEstimator":
        """
        Construct SeverityEstimator with all thresholds loaded from config.yaml.

        Expected config section: ``severity:`` with keys matching __init__ params.
        Falls back to hardcoded defaults for any missing key.

        Args:
            cfg: Project config dict (from load_config()).

        Returns:
            Fully configured SeverityEstimator instance.
        """
        s = cfg.get("severity", {})
        return cls(
            psi_low           = s.get("psi_low",           0.10),
            psi_medium        = s.get("psi_medium",        0.15),
            psi_high          = s.get("psi_high",          0.20),
            psi_critical      = s.get("psi_critical",      0.30),
            error_low         = s.get("error_low",         0.01),
            error_medium      = s.get("error_medium",      0.03),
            error_high        = s.get("error_high",        0.05),
            error_critical    = s.get("error_critical",    0.10),
            trend_threshold   = s.get("trend_threshold",   0.02),
            pred_shift_medium   = s.get("pred_shift_medium",   0.06),
            pred_shift_high     = s.get("pred_shift_high",     0.10),
            pred_entropy_medium = s.get("pred_entropy_medium", 0.12),
            pred_entropy_high   = s.get("pred_entropy_high",   0.20),
            weight_psi        = s.get("weight_psi",        0.27),
            weight_error_rate = s.get("weight_error_rate", 0.27),
            weight_adwin      = s.get("weight_adwin",      0.18),
            weight_pred       = s.get("weight_pred",       0.13),
            weight_ph         = s.get("weight_ph",         0.10),
            weight_trend      = s.get("weight_trend",      0.05),
        )

    def assess(
        self,
        data_result:  Optional[DataDriftResult],
        perf_result:  Optional[PerfDriftResult],
        pred_result:  Optional[PredictionDriftResult] = None,
        persistence:  Optional[PersistenceState]      = None,
    ) -> SeverityAssessment:
        """
        Combine signals from all three monitors into a severity level.

        Args:
            data_result:  From DataDriftMonitor (PSI/KS/MMD). Can be None.
            perf_result:  From PerformanceDriftMonitor (ADWIN/PH). Can be None.
            pred_result:  From PredictionDriftMonitor (score dist). Can be None.
            persistence:  From PersistenceChecker. Can be None (treated as all-persistent
                          if not provided, for backward compatibility).
        """
        # ── Channel 3: Performance signals (label-required) ─────────────
        adwin_signal  = perf_result.adwin_detected     if perf_result else False
        ph_signal     = perf_result.ph_detected        if perf_result else False
        error_rate    = perf_result.current_error_rate if perf_result else 0.0
        error_trend   = perf_result.error_trend        if perf_result else 0.0

        # ── Channel 1: Data drift signals (label-free) ───────────────────
        max_psi       = data_result.max_psi            if data_result else 0.0
        n_alert       = data_result.n_features_alert   if data_result else 0
        mmd_score     = data_result.mmd_score          if data_result else None

        # ── Channel 2: Prediction drift signals (label-free) ─────────────
        pred_detected    = pred_result.drift_detected      if pred_result else False
        pred_mean_shift  = pred_result.mean_shift          if pred_result else 0.0
        pred_entropy_d   = abs(pred_result.entropy_delta)  if pred_result else 0.0
        pred_low_conf    = pred_result.low_confidence_frac if pred_result else 0.0

        # ── Persistence filter ────────────────────────────────────────────
        # If persistence checker not provided, fall back to raw signal (backward compat)
        if persistence is not None:
            persistence_any = persistence.any_persistent
            persistence_all = persistence.all_persistent
            data_persistent = persistence.data_persistent
            pred_persistent = persistence.prediction_persistent
            perf_persistent = persistence.performance_persistent
        else:
            # No persistence check — treat all signals as persistent
            persistence_any = any([
                data_result.drift_detected if data_result else False,
                pred_detected,
                adwin_signal or ph_signal,
            ])
            persistence_all = all([
                data_result.drift_detected if data_result else False,
                pred_detected,
                adwin_signal or ph_signal,
            ])
            data_persistent = data_result.drift_detected if data_result else False
            pred_persistent = pred_detected
            perf_persistent = adwin_signal or ph_signal

        # ── Composite score (weighted fusion) ─────────────────────────────
        # Weights reflect information quality:
        #   - ADWIN/error_rate: highest weight (confirmed errors)
        #   - PSI: high weight (well-established covariate drift metric)
        #   - Prediction drift: moderate weight (proxy, label-free)
        #   - PH/trend: supplementary

        psi_component    = min(max_psi / self.psi_critical, 1.0)
        error_component  = min(error_rate / self.error_critical, 1.0)
        adwin_component  = 1.0 if adwin_signal else 0.0
        ph_component     = 0.5 if ph_signal else 0.0
        trend_component  = min(abs(error_trend) / 0.10, 1.0)

        pred_shift_comp  = min(pred_mean_shift / self.pred_shift_high, 1.0) if pred_detected else 0.0
        pred_entr_comp   = min(pred_entropy_d / self.pred_entropy_high, 1.0) if pred_detected else 0.0
        pred_component   = max(pred_shift_comp, pred_entr_comp)

        # Persistence scaling: if persistence not met, discount the composite score
        persistence_scale = 1.0 if persistence_any else 0.5

        score = persistence_scale * (
            self.weight_psi        * psi_component
            + self.weight_error_rate * error_component
            + self.weight_adwin      * adwin_component
            + self.weight_pred       * pred_component      # channel 2 contribution
            + self.weight_ph         * ph_component
            + self.weight_trend      * trend_component
        )

        # ── Rule-based severity classification ───────────────────────────
        # Rules incorporate persistence: a non-persistent signal cannot reach HIGH/CRITICAL.
        if (
            perf_persistent
            and error_rate >= self.error_critical
            and adwin_signal
            and max_psi >= self.psi_critical
        ):
            level = SeverityLevel.CRITICAL

        elif (
            perf_persistent
            and adwin_signal
            and error_rate >= self.error_high
            and (data_persistent or pred_persistent)
            and max_psi >= self.psi_high
        ):
            level = SeverityLevel.HIGH

        elif (
            persistence_any
            and (adwin_signal or ph_signal or pred_detected)
            and (error_rate >= self.error_medium or max_psi >= self.psi_medium or
                 pred_mean_shift >= self.pred_shift_medium)
        ):
            level = SeverityLevel.MEDIUM

        elif (
            max_psi >= self.psi_low
            or error_rate >= self.error_low
            or pred_detected
        ):
            level = SeverityLevel.LOW

        else:
            level = SeverityLevel.NONE

        # ── Recommended action ───────────────────────────────────────────
        actions = {
            SeverityLevel.NONE:     "Continue monitoring. No action required.",
            SeverityLevel.LOW:      "Increase monitoring frequency. Watch for signal persistence.",
            SeverityLevel.MEDIUM:   "Signals persistent. Collect evidence. Prepare challenger.",
            SeverityLevel.HIGH:     "Train challenger now. Run validation gate.",
            SeverityLevel.CRITICAL: "Emergency adaptation — immediate challenger training.",
        }

        explanation = (
            f"PSI={max_psi:.4f} ({n_alert} features alert) | "
            f"ADWIN={'fired' if adwin_signal else 'stable'} | "
            f"PH={'fired' if ph_signal else 'stable'} | "
            f"ErrorRate={error_rate:.4f} | "
            f"ErrorTrend={error_trend:+.4f} | "
            f"PredDrift={'yes' if pred_detected else 'no'} "
            f"(shift={pred_mean_shift:.4f}, entropyΔ={pred_entropy_d:.4f}) | "
            f"Persistence=any:{persistence_any}/all:{persistence_all} | "
            f"Score={score:.3f}"
        )

        assessment = SeverityAssessment(
            level              = level,
            score              = float(score),
            adwin_signal       = adwin_signal,
            ph_signal          = ph_signal,
            max_psi            = max_psi,
            error_rate         = error_rate,
            error_trend        = error_trend,
            mmd_score          = mmd_score,
            n_features_alert   = n_alert,
            pred_drift_detected    = pred_detected,
            pred_mean_shift        = pred_mean_shift,
            pred_entropy_delta     = pred_entropy_d,
            pred_low_conf_frac     = pred_low_conf,
            persistence_any        = persistence_any,
            persistence_all        = persistence_all,
            recommended_action = actions[level],
            explanation        = explanation,
        )

        if level >= SeverityLevel.HIGH:
            log.warning(f"[Severity] {level.name}: {explanation}")
        else:
            log.debug(f"[Severity] {level.name}: {explanation}")

        return assessment
