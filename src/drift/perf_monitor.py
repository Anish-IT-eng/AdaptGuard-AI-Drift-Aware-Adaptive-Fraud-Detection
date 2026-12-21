"""
AdaptGuard AI — Performance Drift Monitor (Label-Required Channel)
Monitors model error rates using ADWIN and Page-Hinkley.

IMPORTANT: This monitor requires CONFIRMED labels.
In this system, labels arrive after a delay (1–7 days).
Therefore this monitor CANNOT fire in real-time — it fires only after
the delayed label buffer releases a confirmed label.

Architecture role: Second drift signal — confirms genuine concept drift
once labels provide evidence of model error-rate changes.
"""

import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from collections import deque

from src.utils.logger import get_logger
from src.utils.config import load_config

log = get_logger("drift.perf_monitor")


class _PurePythonADWIN:
    """
    Pure-Python Bifet & Gavalda (2007) ADWIN2 detector fallback.
    Used only when river.drift.ADWIN cannot be imported (e.g., native DLL blocked).
    Exposes the same interface: update(val), estimation, drift_detected, width.
    """

    def __init__(
        self,
        delta: float = 0.002,
        clock: int = 32,
        max_buckets: int = 5,
        min_window_length: int = 5,
        grace_period: int = 10,
    ):
        self.delta = delta
        self.clock = clock
        self.max_buckets = max_buckets
        self.min_window_length = min_window_length
        self.grace_period = grace_period

        self._buckets: list[list[tuple[float, float]]] = [[]]
        self._total = 0.0
        self._variance = 0.0
        self._width = 0
        self._mintime = 0
        self.drift_detected = False

    @property
    def estimation(self) -> float:
        return self._total / self._width if self._width > 0 else 0.0

    @property
    def width(self) -> int:
        return self._width

    def _insert_bucket(self, value: float) -> None:
        # New level-0 bucket of size 1
        self._buckets[0].insert(0, (value, 0.0))
        if self._width > 0:
            inc_var = (
                (self._width / (self._width + 1.0))
                * ((value - self._total / self._width) ** 2)
            )
            self._variance += inc_var
        self._total += value
        self._width += 1

        # Compress buckets
        for lvl in range(len(self._buckets)):
            if len(self._buckets[lvl]) > self.max_buckets:
                if lvl + 1 >= len(self._buckets):
                    self._buckets.append([])
                b1 = self._buckets[lvl].pop()
                b2 = self._buckets[lvl].pop()
                n1 = 1 << lvl
                u1 = b1[0] / n1
                u2 = b2[0] / n1
                merged_sum = b1[0] + b2[0]
                merged_var = b1[1] + b2[1] + n1 * 0.5 * ((u1 - u2) ** 2)
                self._buckets[lvl + 1].insert(0, (merged_sum, merged_var))
            else:
                break

    def _delete_tail(self) -> int:
        # Remove oldest bucket at highest non-empty level
        for lvl in range(len(self._buckets) - 1, -1, -1):
            if self._buckets[lvl]:
                b_sum, b_var = self._buckets[lvl].pop()
                n = 1 << lvl
                self._width -= n
                self._total -= b_sum
                if self._width > 0:
                    u_old = b_sum / n
                    u_rem = self._total / self._width
                    self._variance -= b_var + (n * self._width / (n + self._width)) * ((u_old - u_rem) ** 2)
                    if self._variance < 0.0:
                        self._variance = 0.0
                else:
                    self._variance = 0.0
                if not self._buckets[-1] and len(self._buckets) > 1:
                    self._buckets.pop()
                return n
        return 0

    def update(self, value: float) -> None:
        self._mintime += 1
        self._insert_bucket(float(value))
        self.drift_detected = False

        if self._mintime % self.clock != 0 or self._width <= self.grace_period:
            return

        reduce_width = True
        while reduce_width:
            reduce_width = False
            n0 = 0
            n1 = self._width
            u0 = 0.0
            u1 = self._total
            # Scan from oldest bucket (highest level, tail) toward newest
            for lvl in range(len(self._buckets) - 1, -1, -1):
                if not self._buckets[lvl]:
                    continue
                n_b = 1 << lvl
                for b_sum, _ in reversed(self._buckets[lvl]):
                    n0 += n_b
                    n1 -= n_b
                    u0 += b_sum
                    u1 -= b_sum
                    if n0 >= self.min_window_length and n1 >= self.min_window_length:
                        mu0 = u0 / n0
                        mu1 = u1 / n1
                        m = 1.0 / n0 + 1.0 / n1
                        d_prime = math.log(2.0 * math.log(max(self._width, 2)) / self.delta)
                        var_w = self._variance / self._width if self._width > 0 else 0.0
                        eps = math.sqrt(2.0 * m * var_w * d_prime) + (2.0 / 3.0) * m * d_prime
                        if abs(mu0 - mu1) > eps:
                            self.drift_detected = True
                            self._delete_tail()
                            reduce_width = True
                            break
                if reduce_width:
                    break


@dataclass
class PerfDriftResult:
    """Result from one performance monitoring update."""
    n_samples_processed: int
    adwin_detected:      bool
    ph_detected:         bool
    current_error_rate:  float
    error_trend:         float          # positive = error rate increasing
    detection_event:     bool           # True if any detector fired
    detector_fired:      str            = ""  # "ADWIN" | "PH" | "ADWIN+PH" | ""


class ADWINMonitor:
    """
    ADWIN (Adaptive Windowing) drift detector.

    Monitors a stream of binary prediction errors (0=correct, 1=wrong).
    Requires confirmed labels to compute errors.

    ADWIN automatically shrinks its window when it detects a statistically
    significant change in the mean of sub-windows (Hoeffding bound).

    Reference: river.drift.ADWIN (riverml.xyz)
    """

    def __init__(self, delta: float = 0.002):
        self.delta  = delta
        self._adwin = None
        self._init_adwin()
        self.detected        = False
        self.n_samples       = 0
        self.current_mean    = 0.0

    def _init_adwin(self):
        try:
            from river.drift import ADWIN
            self._adwin = ADWIN(delta=self.delta)
            log.debug(f"ADWIN initialized with delta={self.delta}")
        except ImportError:
            log.warning(
                "river.drift.ADWIN unavailable (DLL blocked or missing); "
                "using pure-Python ADWIN2 fallback."
            )
            self._adwin = _PurePythonADWIN(delta=self.delta)

    def update(self, error: int) -> bool:
        """
        Update ADWIN with a binary error signal.

        Args:
            error: 1 if model prediction was wrong, 0 if correct.
                   REQUIRES a confirmed label to compute.

        Returns:
            True if drift detected.
        """
        if self._adwin is None:
            return False

        self._adwin.update(error)
        self.n_samples    += 1
        self.current_mean  = self._adwin.estimation
        self.detected      = self._adwin.drift_detected

        if self.detected:
            log.warning(
                f"[ADWIN] DRIFT DETECTED at sample #{self.n_samples} | "
                f"error_rate={self.current_mean:.4f}"
            )

        return self.detected

    def reset(self) -> None:
        self._init_adwin()
        self.detected     = False
        self.n_samples    = 0
        self.current_mean = 0.0


class PageHinkleyMonitor:
    """
    Page-Hinkley change detection test.

    Detects abrupt increases in a stream's mean.
    Used as a secondary performance drift detector.

    Requires confirmed labels to compute prediction errors.
    """

    def __init__(self, threshold: float = 50, alpha: float = 0.9999):
        self.threshold  = threshold
        self.alpha      = alpha
        self._sum       = 0.0
        self._min_sum   = 0.0
        self._mean      = 0.0
        self.n_samples  = 0
        self.detected   = False

    def update(self, value: float) -> bool:
        """
        Update PH with a new error value.

        Args:
            value: Prediction error (0 or 1) after confirmed label.

        Returns:
            True if drift detected.
        """
        self.n_samples += 1
        self._mean = self._mean + (value - self._mean) / self.n_samples
        self._sum  = self._sum * self.alpha + (value - self._mean - 0.01)

        if self._sum < self._min_sum:
            self._min_sum = self._sum

        ph_statistic  = self._sum - self._min_sum
        self.detected = ph_statistic > self.threshold

        if self.detected:
            log.warning(
                f"[PageHinkley] DRIFT DETECTED at sample #{self.n_samples} | "
                f"PH_stat={ph_statistic:.2f}"
            )

        return self.detected

    def reset(self) -> None:
        self._sum     = 0.0
        self._min_sum = 0.0
        self._mean    = 0.0
        self.n_samples = 0
        self.detected  = False


# ---------------------------------------------------------------------------
# Unified Performance Monitor
# ---------------------------------------------------------------------------

class PerformanceDriftMonitor:
    """
    Orchestrates ADWIN and Page-Hinkley for performance-based drift detection.

    Called ONLY when a confirmed label becomes available from the delayed-label buffer.
    Feeds on prediction errors — therefore it is a PERFORMANCE drift detector,
    not a real-time data drift detector.
    """

    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or load_config()
        dc  = cfg["drift"]

        self.adwin = ADWINMonitor(delta=dc["adwin"]["delta"])
        self.ph    = PageHinkleyMonitor(
            threshold = dc["page_hinkley"]["threshold"],
            alpha     = dc["page_hinkley"]["alpha"],
        )

        self._error_buffer: deque = deque(maxlen=500)  # Rolling error rate buffer
        self._error_sum: int = 0
        self.n_processed = 0
        self.history: list[PerfDriftResult] = []

    def update(self, y_true: int, y_pred: int) -> PerfDriftResult:
        """
        Update monitors with a confirmed prediction-label pair.

        Args:
            y_true: Confirmed ground-truth fraud label (requires delay wait).
            y_pred: The prediction made at transaction time.

        Returns:
            PerfDriftResult with current state.
        """
        error = int(y_true != y_pred)

        adwin_detected = self.adwin.update(error)
        ph_detected    = self.ph.update(float(error))

        if len(self._error_buffer) == 500:
            self._error_sum -= self._error_buffer[0]
        self._error_buffer.append(error)
        self._error_sum += error
        self.n_processed += 1

        buf_len = len(self._error_buffer)
        current_error_rate = self._error_sum / buf_len if buf_len else 0.0

        # Error trend: compare recent 50 vs previous 50 (only slice when needed)
        if buf_len >= 100:
            buf_list = list(self._error_buffer)
            error_trend = (sum(buf_list[-50:]) - sum(buf_list[-100:-50])) / 50.0
        else:
            error_trend = 0.0

        any_detected = adwin_detected or ph_detected
        fired = (
            "ADWIN+PH" if (adwin_detected and ph_detected)
            else "ADWIN"  if adwin_detected
            else "PH"     if ph_detected
            else ""
        )

        result = PerfDriftResult(
            n_samples_processed = self.n_processed,
            adwin_detected      = adwin_detected,
            ph_detected         = ph_detected,
            current_error_rate  = current_error_rate,
            error_trend         = error_trend,
            detection_event     = any_detected,
            detector_fired      = fired,
        )

        self.history.append(result)
        return result

    def reset_detectors(self) -> None:
        """Reset drift detectors after adaptation (prevent re-triggering)."""
        self.adwin.reset()
        self.ph.reset()
        log.info("[PerfMonitor] Detectors reset after adaptation.")

    @property
    def current_error_rate(self) -> float:
        return float(np.mean(self._error_buffer)) if self._error_buffer else 0.0
