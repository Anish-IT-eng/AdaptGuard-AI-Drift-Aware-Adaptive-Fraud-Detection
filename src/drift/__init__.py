"""
AdaptGuard AI — Drift Package Public API

3-Channel Architecture:
  Channel 1 — Data Drift    (PSI/KS/MMD,      label-free, immediate)
  Channel 2 — Prediction    (Score dist. mon., label-free, per-prediction)
  Channel 3 — Performance   (ADWIN/PH,         label-required, delayed)

All channels flow through:
  PersistenceChecker → SeverityEstimator → DriftOrchestrator
"""

# Channel 1 — Data drift
from src.drift.data_monitor import DataDriftMonitor, DataDriftResult

# Channel 2 — Prediction drift (new)
from src.drift.prediction_monitor import PredictionDriftMonitor, PredictionDriftResult

# Channel 3 — Performance drift
from src.drift.perf_monitor import PerformanceDriftMonitor, PerfDriftResult

# Persistence filter (gates all 3 channels before severity)
from src.drift.persistence import PersistenceChecker, PersistenceState

# Severity fusion (combines all 3 channels + persistence)
from src.drift.severity import SeverityEstimator, SeverityLevel, SeverityAssessment

# Unified 3-channel orchestrator (primary entry point)
from src.drift.monitor import DriftOrchestrator, DriftStep

__all__ = [
    # Channel 1
    "DataDriftMonitor",
    "DataDriftResult",
    # Channel 2
    "PredictionDriftMonitor",
    "PredictionDriftResult",
    # Channel 3
    "PerformanceDriftMonitor",
    "PerfDriftResult",
    # Persistence
    "PersistenceChecker",
    "PersistenceState",
    # Severity
    "SeverityEstimator",
    "SeverityLevel",
    "SeverityAssessment",
    # Orchestrator
    "DriftOrchestrator",
    "DriftStep",
]
