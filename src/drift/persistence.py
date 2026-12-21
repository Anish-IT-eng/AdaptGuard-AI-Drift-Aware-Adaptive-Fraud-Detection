"""
AdaptGuard AI — Drift Persistence Checker

PURPOSE:
  Filters transient drift signals from sustained drift signals before
  severity assessment and adaptation decisions.

PROBLEM IT SOLVES:
  A single drift detection event can be a false positive —
  a one-off statistical fluctuation, a seasonal spike, or
  a short-lived external event. Acting on transient signals
  wastes adaptation budget and risks deploying an unnecessary challenger.

ARCHITECTURE ROLE:
  Sits between DRIFT FUSION and SEVERITY in the pipeline:

    DRIFT FUSION
         ↓
    PERSISTENCE CHECK  ← this module
         ↓
       SEVERITY

HOW IT WORKS:
  Maintains a sliding history of recent channel signals.
  A signal is "persistent" only if it has been active for at least
  `min_consecutive` consecutive windows, OR has been active in at least
  `min_fraction` of the last `window` observations.

  Both conditions can be configured independently per channel.
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional

from src.utils.logger import get_logger

log = get_logger("drift.persistence")


@dataclass
class PersistenceState:
    """Snapshot of persistence status for all three channels."""
    data_persistent:       bool  = False   # PSI/KS/MMD channel
    prediction_persistent: bool  = False   # Confidence distribution channel
    performance_persistent: bool = False   # ADWIN/PH channel (label-required)
    any_persistent:        bool  = False   # True if ANY channel is persistent
    all_persistent:        bool  = False   # True if ALL active channels are persistent

    data_active_frac:       float = 0.0   # fraction of recent windows with data drift
    prediction_active_frac: float = 0.0
    performance_active_frac: float = 0.0

    data_consecutive:       int = 0        # consecutive windows with data drift
    prediction_consecutive: int = 0
    performance_consecutive: int = 0

    explanation: str = ""


class ChannelPersistenceTracker:
    """
    Tracks signal persistence for a single drift channel.

    Args:
        window:           Number of recent signal observations to track.
        min_consecutive:  Minimum consecutive positives to declare persistent.
        min_fraction:     OR: minimum fraction of window that must be positive.
    """

    def __init__(
        self,
        window:          int   = 5,
        min_consecutive: int   = 2,
        min_fraction:    float = 0.40,
    ):
        self.window          = window
        self.min_consecutive = min_consecutive
        self.min_fraction    = min_fraction
        self._history: deque[bool] = deque(maxlen=window)
        self._consecutive: int = 0

    def update(self, signal: bool) -> None:
        """Feed one new signal observation (True = drift detected this window)."""
        self._history.append(signal)
        if signal:
            self._consecutive += 1
        else:
            self._consecutive = 0

    @property
    def is_persistent(self) -> bool:
        """
        True if the signal satisfies EITHER the consecutive OR fraction criterion.
        Returns False if history is too short to evaluate.
        """
        if len(self._history) < self.min_consecutive:
            return False  # not enough history yet
        consecutive_ok = self._consecutive >= self.min_consecutive
        fraction_ok    = self.active_fraction >= self.min_fraction
        return consecutive_ok or fraction_ok

    @property
    def active_fraction(self) -> float:
        """Fraction of the last `window` observations that were positive."""
        if len(self._history) == 0:
            return 0.0
        return sum(self._history) / len(self._history)

    @property
    def consecutive_count(self) -> int:
        return self._consecutive

    def reset(self) -> None:
        """Reset history (call after successful adaptation)."""
        self._history.clear()
        self._consecutive = 0


class PersistenceChecker:
    """
    Three-channel persistence checker for the AdaptGuard AI pipeline.

    Tracks drift signal persistence across:
      - Channel 1: Data drift (PSI/KS/MMD)
      - Channel 2: Prediction drift (confidence distribution)
      - Channel 3: Performance drift (ADWIN/PH)

    Usage in streaming loop:
        # After each drift detection step:
        state = checker.update(
            data_signal=data_result.drift_detected,
            prediction_signal=pred_result.drift_detected,
            performance_signal=perf_result.detection_event,
        )
        if state.any_persistent:
            # proceed to severity assessment
    """

    def __init__(
        self,
        # Channel 1 — Data drift (PSI/KS/MMD) — checked per batch
        data_window:          int   = 5,
        data_min_consecutive: int   = 2,
        data_min_fraction:    float = 0.40,

        # Channel 2 — Prediction drift — checked per batch
        pred_window:          int   = 5,
        pred_min_consecutive: int   = 2,
        pred_min_fraction:    float = 0.40,

        # Channel 3 — Performance drift (ADWIN/PH) — checked per confirmed label
        # Lower window/consecutive since ADWIN already has built-in statistical
        # guarantees; we still require minimal persistence to avoid single-event spikes.
        perf_window:          int   = 3,
        perf_min_consecutive: int   = 1,
        perf_min_fraction:    float = 0.33,
    ):
        self._data = ChannelPersistenceTracker(
            window=data_window,
            min_consecutive=data_min_consecutive,
            min_fraction=data_min_fraction,
        )
        self._pred = ChannelPersistenceTracker(
            window=pred_window,
            min_consecutive=pred_min_consecutive,
            min_fraction=pred_min_fraction,
        )
        self._perf = ChannelPersistenceTracker(
            window=perf_window,
            min_consecutive=perf_min_consecutive,
            min_fraction=perf_min_fraction,
        )
        self.history: list[PersistenceState] = []
        self._was_any_persistent: bool = False

    @classmethod
    def from_config(cls, cfg: dict) -> "PersistenceChecker":
        """
        Construct PersistenceChecker with all params loaded from config.yaml.

        Expected config section: ``persistence:`` with keys:
          data_window, data_min_consecutive, data_min_fraction,
          pred_window, pred_min_consecutive, pred_min_fraction,
          perf_window, perf_min_consecutive, perf_min_fraction

        Falls back to hardcoded defaults for any missing key.

        Args:
            cfg: Project config dict (from load_config()).

        Returns:
            Fully configured PersistenceChecker instance.
        """
        p = cfg.get("persistence", {})
        return cls(
            data_window          = p.get("data_window",          5),
            data_min_consecutive = p.get("data_min_consecutive", 2),
            data_min_fraction    = p.get("data_min_fraction",    0.40),
            pred_window          = p.get("pred_window",          5),
            pred_min_consecutive = p.get("pred_min_consecutive", 2),
            pred_min_fraction    = p.get("pred_min_fraction",    0.40),
            perf_window          = p.get("perf_window",          3),
            perf_min_consecutive = p.get("perf_min_consecutive", 1),
            perf_min_fraction    = p.get("perf_min_fraction",    0.33),
        )


    def update(
        self,
        data_signal:        bool,
        prediction_signal:  bool,
        performance_signal: bool,
    ) -> PersistenceState:
        """
        Feed one new round of signals from all three channels.

        Args:
            data_signal:        True if data drift detected in this batch.
            prediction_signal:  True if prediction drift detected in this batch.
            performance_signal: True if ADWIN or PH fired on this label.

        Returns:
            PersistenceState reflecting current persistence status.
        """
        self._data.update(data_signal)
        self._pred.update(prediction_signal)
        self._perf.update(performance_signal)

        data_pers  = self._data.is_persistent
        pred_pers  = self._pred.is_persistent
        perf_pers  = self._perf.is_persistent

        any_pers   = data_pers or pred_pers or perf_pers
        all_pers   = data_pers and pred_pers and perf_pers

        explanation = (
            f"Data={'PERSISTENT' if data_pers else 'transient'} "
            f"(frac={self._data.active_fraction:.2f}, consec={self._data.consecutive_count}) | "
            f"Prediction={'PERSISTENT' if pred_pers else 'transient'} "
            f"(frac={self._pred.active_fraction:.2f}, consec={self._pred.consecutive_count}) | "
            f"Performance={'PERSISTENT' if perf_pers else 'transient'} "
            f"(frac={self._perf.active_fraction:.2f}, consec={self._perf.consecutive_count})"
        )

        state = PersistenceState(
            data_persistent        = data_pers,
            prediction_persistent  = pred_pers,
            performance_persistent = perf_pers,
            any_persistent         = any_pers,
            all_persistent         = all_pers,
            data_active_frac       = self._data.active_fraction,
            prediction_active_frac = self._pred.active_fraction,
            performance_active_frac = self._perf.active_fraction,
            data_consecutive       = self._data.consecutive_count,
            prediction_consecutive = self._pred.consecutive_count,
            performance_consecutive = self._perf.consecutive_count,
            explanation            = explanation,
        )

        self.history.append(state)

        if any_pers and not self._was_any_persistent:
            log.info(f"[Persistence] PERSISTENT signal(s): {explanation}")
        else:
            log.debug(f"[Persistence] State: {explanation}")
        self._was_any_persistent = any_pers

        return state

    def reset_all(self) -> None:
        """
        Reset all channel histories after a successful adaptation.
        Prevents the same drift signals from immediately re-triggering.
        """
        self._data.reset()
        self._pred.reset()
        self._perf.reset()
        self._was_any_persistent = False
        log.info("[Persistence] All channel histories reset after adaptation.")

    def reset_performance_channel(self) -> None:
        """
        Reset only the performance channel (e.g., after ADWIN internal reset).
        Data and prediction channels continue tracking.
        """
        self._perf.reset()
        log.info("[Persistence] Performance channel history reset.")

    def get_status(self) -> dict:
        """Serializable status for API/dashboard."""
        return {
            "data_persistent":         self._data.is_persistent,
            "data_active_frac":        self._data.active_fraction,
            "data_consecutive":        self._data.consecutive_count,
            "prediction_persistent":   self._pred.is_persistent,
            "prediction_active_frac":  self._pred.active_fraction,
            "prediction_consecutive":  self._pred.consecutive_count,
            "performance_persistent":  self._perf.is_persistent,
            "performance_active_frac": self._perf.active_fraction,
            "performance_consecutive": self._perf.consecutive_count,
        }
