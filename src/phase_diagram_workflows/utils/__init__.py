"""Shared helpers: the recipe for an executor, nested batches of jobs and result folders."""

from . import nested_batch
from .executor_spec import ExecutorSpec
from .nested_batch import run_nested_batch

__all__ = [
    "ExecutorSpec",
    "run_nested_batch",
]
