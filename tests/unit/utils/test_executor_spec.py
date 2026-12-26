"""Unit tests for `ExecutorSpec` in phase_diagram_workflows.utils.executor_spec."""

import pytest

from phase_diagram_workflows.utils.executor_spec import ExecutorSpec


def test_run_time_max_is_accepted():
    ExecutorSpec(dict, {"resource_dict": {"queue": "cmmg", "run_time_max": 3600}})


def test_the_old_run_time_limit_key_is_refused():
    with pytest.raises(ValueError, match="run_time_max"):
        ExecutorSpec(dict, {"resource_dict": {"queue": "cmmg", "run_time_limit": 3600}})


def test_no_resource_dict_is_fine():
    ExecutorSpec(dict, {"cache_directory": "cache"})
