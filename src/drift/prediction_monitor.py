"""
AdaptGuard AI — Prediction Drift Monitor (Label-Free Channel 2)

Monitors changes in P(score | X) — the distribution of the model's output
probability scores. This is the MIDDLE channel in the 3-channel architecture:

  CHANNEL 1 — Data Drift (PSI/KS/MMD):    monitors P(X)  — feature distributions
  CHANNEL 2 — Prediction Drift (this):     monitors P(ŷ)  — output score distribution
  CHANNEL 3 — Performance Drift (ADWIN/PH): monitors P(Y|X) — confirmed error rate

WHY THIS CHANNEL EXISTS:
  - Channel 3 (ADWIN) can only fire AFTER confirmed labels arrive (1–7 day delay).
  - Channel 1 (PSI) detects input shift but cannot see model response.
  - Channel 2 fills the gap: if the model's confidence distribution drifts,
    it is a strong early-warning signal that something has changed —
    before we have confirmed error evidence.

LABEL REQUIREMENT: ❌ None — fires immediately on every prediction.

Detectors used:
  - Mean-shift detection:    significant change in mean prediction probability
  - Entropy monitor:         collapse or explosion in score entropy
  - KS test on score dist:   non-parametric full-distribution comparison
  - Confidence band tracker: fraction of predictions in low-confidence zone [0.3, 0.7]
"""

import numpy as np
from scipy import stats
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from src.utils.logger import get_logger

log = get_logger("drift.prediction_monitor")


@dataclass
class PredictionDriftResult:
    """Result from one prediction drift monitoring cycle."""
    n_samples:           int   = 0
    mean_score_ref:      float = 0.0
    mean_score_current:  float = 0.0
    mean_shift:          float = 0.0        # |mean_current - mean_ref|
    entropy_ref:         float = 0.0
    entropy_current:     float = 0.0
    entropy_delta:       float = 0.0        # entropy_current - entropy_ref
    ks_statistic:        float = 0.0
    ks_p_value:          float = 1.0
    low_confidence_frac: float = 0.0        # fraction in [0.3, 0.7] uncertainty zone
    drift_detected:      bool  = False
    signals_fired:       list  = field(default_factory=list)
    summary:             str   = ""


class PredictionDriftMonitor:
    """
    Monitors the distribution of model output probabilities over a rolling window.

    Architecture role:
        Label-free early warning between data drift (immediate) and
        performance drift (delayed). Fires when the model's scoring
        behaviour changes significantly from its reference period.

    Usage:
        # Called after every prediction — no label needed
        result = monitor.update(prob_score)

        # Periodic full-window analysis
        result = monitor.analyze(timestamp)
    """

    def __init__(
        self,
        window_size:          int   = 500,    # rolling window of recent predictions
        reference_size:       int   = 1000,   # reference burn-in window
        mean_shift_threshold: float = 0.08,   # |Δmean| threshold for alert
        entropy_delta_thresh: float = 0.15,   # |Δentropy| threshold for alert
        ks_alpha:             float = 0.05,   # KS test significance level
        low_conf_low:         float = 0.30,   # low-confidence zone lower bound
        low_conf_high:        float = 0.70,   # low-confidence zone upper bound
        low_conf_threshold:   float = 0.40,   # fraction threshold to flag uncertain preds
        n_bins:               int   = 20,     # bins for entropy calculation
    ):
        self.window_size          = window_size
        self.reference_size       = reference_size
        self.mean_shift_threshold = mean_shift_threshold
        self.entropy_delta_thresh = entropy_delta_thresh
        self.ks_alpha             = ks_alpha
        self.low_conf_low         = low_conf_low
        self.low_conf_high        = low_conf_high
        self.low_conf_threshold   = low_conf_threshold
        self.n_bins               = n_bins

        # Rolling window of recent prediction scores
        self._window: deque = deque(maxlen=window_size)
        # Reference scores collected during burn-in
        self._reference: Optional[np.ndarray] = None
        self._is_initialized: bool = False
        self._n_scores_seen: int = 0

        # History
        self.history: list[PredictionDriftResult] = []

    @classmethod
    def from_config(cls, cfg: dict) -> "PredictionDriftMonitor":
        """
        Construct PredictionDriftMonitor with all params loaded from config.yaml.

        Expected config section: ``prediction_monitor:`` with keys:
          window_size, reference_size, mean_shift_threshold, entropy_delta_thresh,
          ks_alpha, low_conf_low, low_conf_high, low_conf_threshold

        Falls back to hardcoded defaults for any missing key.

        Args:
            cfg: Project config dict (from load_config()).

        Returns:
            Fully configured PredictionDriftMonitor instance.
        """
        pm = cfg.get("prediction_monitor", {})
        return cls(
            window_size          = pm.get("window_size",          500),
            reference_size       = pm.get("reference_size",       1000),
            mean_shift_threshold = pm.get("mean_shift_threshold", 0.08),
            entropy_delta_thresh = pm.get("entropy_delta_thresh", 0.15),
            ks_alpha             = pm.get("ks_alpha",             0.05),
            low_conf_low         = pm.get("low_conf_low",         0.30),
            low_conf_high        = pm.get("low_conf_high",        0.70),
            low_conf_threshold   = pm.get("low_conf_threshold",   0.40),
        )


    # ------------------------------------------------------------------
    # Core update — called on every single prediction
    # ------------------------------------------------------------------

    def update(self, prob_score: float) -> None:
        """
        Feed one prediction probability score into the monitor.

        Call this immediately after the model produces a score,
        before the label is known.

        Args:
            prob_score: Model output probability in [0.0, 1.0].
        """
        self._window.append(float(prob_score))
        self._n_scores_seen += 1

        # Capture reference from the first `reference_size` predictions
        if not self._is_initialized and self._n_scores_seen >= self.reference_size:
            self._reference = np.array(list(self._window))
            self._is_initialized = True
            log.info(
                f"[PredictionMonitor] Reference set: "
                f"n={len(self._reference)} | "
                f"mean={self._reference.mean():.4f} | "
                f"std={self._reference.std():.4f}"
            )

    # ------------------------------------------------------------------
    # Periodic analysis — called on each monitoring batch
    # ------------------------------------------------------------------

    def analyze(self) -> PredictionDriftResult:
        """
        Analyse the current rolling window against the reference distribution.

        Returns:
            PredictionDriftResult with all signals.
            drift_detected=False if reference not yet established.
        """
        current_scores = np.array(list(self._window))
        n = len(current_scores)

        if not self._is_initialized or n < 50:
            return PredictionDriftResult(
                n_samples=n,
                summary="Insufficient data — reference not yet established.",
            )

        ref = self._reference

        # --- Mean shift ---
        mean_ref     = float(ref.mean())
        mean_current = float(current_scores.mean())
        mean_shift   = abs(mean_current - mean_ref)

        # --- Entropy (histogram-based) ---
        bins = np.linspace(0.0, 1.0, self.n_bins + 1)
        ref_hist, _  = np.histogram(ref, bins=bins, density=True)
        cur_hist, _  = np.histogram(current_scores, bins=bins, density=True)

        # Normalise to probabilities, avoid log(0)
        ref_probs = ref_hist / (ref_hist.sum() + 1e-10)
        cur_probs = cur_hist / (cur_hist.sum() + 1e-10)
        ref_probs = np.where(ref_probs == 0, 1e-10, ref_probs)
        cur_probs = np.where(cur_probs == 0, 1e-10, cur_probs)

        entropy_ref     = float(-np.sum(ref_probs * np.log(ref_probs)))
        entropy_current = float(-np.sum(cur_probs * np.log(cur_probs)))
        entropy_delta   = entropy_current - entropy_ref

        # --- KS test ---
        ks_stat, ks_p = stats.ks_2samp(ref, current_scores)

        # --- Low-confidence fraction ---
        low_conf_mask   = (current_scores >= self.low_conf_low) & (current_scores <= self.low_conf_high)
        low_conf_frac   = float(low_conf_mask.mean())

        # --- Signal firing ---
        signals_fired = []
        if mean_shift >= self.mean_shift_threshold:
            signals_fired.append(f"MEAN_SHIFT({mean_shift:.4f})")
        if abs(entropy_delta) >= self.entropy_delta_thresh:
            signals_fired.append(f"ENTROPY_DELTA({entropy_delta:+.4f})")
        if ks_p < self.ks_alpha:
            signals_fired.append(f"KS_TEST(p={ks_p:.4f})")
        if low_conf_frac >= self.low_conf_threshold:
            signals_fired.append(f"LOW_CONFIDENCE({low_conf_frac:.3f})")

        drift_detected = len(signals_fired) >= 1

        summary = (
            f"MeanShift={mean_shift:.4f} | "
            f"EntropyΔ={entropy_delta:+.4f} | "
            f"KS_p={ks_p:.4f} | "
            f"LowConf={low_conf_frac:.3f} | "
            f"Signals={signals_fired}"
        )

        result = PredictionDriftResult(
            n_samples           = n,
            mean_score_ref      = mean_ref,
            mean_score_current  = mean_current,
            mean_shift          = mean_shift,
            entropy_ref         = entropy_ref,
            entropy_current     = entropy_current,
            entropy_delta       = entropy_delta,
            ks_statistic        = float(ks_stat),
            ks_p_value          = float(ks_p),
            low_confidence_frac = low_conf_frac,
            drift_detected      = drift_detected,
            signals_fired       = signals_fired,
            summary             = summary,
        )

        self.history.append(result)

        if drift_detected:
            log.warning(f"[PredictionMonitor] DRIFT DETECTED: {summary}")
        else:
            log.debug(f"[PredictionMonitor] Stable: {summary}")

        return result

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        """True once reference has been established from burn-in window."""
        return self._is_initialized

    @property
    def n_scores_seen(self) -> int:
        return self._n_scores_seen

    def reset_reference(self) -> None:
        """
        Reset reference to current window after a successful adaptation.
        Call this after the production model is replaced so the new model's
        scoring behaviour becomes the new baseline.
        """
        if len(self._window) >= self.reference_size // 2:
            self._reference = np.array(list(self._window))
            log.info(
                f"[PredictionMonitor] Reference reset after adaptation | "
                f"n={len(self._reference)} | mean={self._reference.mean():.4f}"
            )
        else:
            log.warning(
                "[PredictionMonitor] Cannot reset reference — window too small. "
                "Will re-initialise naturally."
            )
            self._is_initialized = False
