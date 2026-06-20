"""
TSCT-EEG: Temporal Sheaf Cohomology Tracking for neurophysiological signal analysis.

Public API surface — import the TSCTPipeline for end-to-end inference,
or import individual modules for custom pipelines.
"""
from tsct.pipeline import TSCTPipeline  # noqa: F401

__version__ = "0.1.0"
__all__ = ["TSCTPipeline"]
