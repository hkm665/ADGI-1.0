"""Compatibility import for the production ADGI joint-code objective.

The implementation lives in adgi.native_code_objective so native model code
and isolated experiments use the same tested objective implementation.
"""
from adgi.native_code_objective import ADGIJointCodeObjective

__all__ = ["ADGIJointCodeObjective"]
