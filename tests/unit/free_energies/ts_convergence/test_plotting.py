"""
Unit tests for `plot_forward_backward` in phase_diagram_workflows.free_energies.ts_convergence.plotting.

`gather_calphy_results_detailed` is stubbed with synthetic forward/backward sweeps, so no calphy output
is needed; the bracket log is the real one, written by `_record_bracket` into a temporary directory.
"""

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import phase_diagram_workflows.free_energies.ts_convergence.plotting as plotting_module
import phase_diagram_workflows.free_energies.ts_convergence.single as single_module
from phase_diagram_workflows.free_energies.ts_convergence.plotting import plot_criteria_vs_concentration, plot_forward_backward


def sweep(t_low, t_high, gap):
    """A sweep whose backward branch ends `gap` eV/atom away from where the forward one starts; `gap` is also its ts_dissipation (= the criterion)."""
    lam = np.linspace(1.0, t_low / t_high, 50)
    forward = np.linspace(0.0, 0.1, 50)
    backward = np.linspace(0.1, 0.0, 50) + gap
    return pd.DataFrame([{
        "forward_energy_diff": [forward],
        "backward_energy_diff": [backward],
        "ts_dissipation": gap,
        "forward_lambda": [lam],
        "backward_lambda": [lam[::-1]],
    }])


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = str(tmp_path / "structure")
    for bracket, criterion in [((300.0, 1000.0), 0.03), ((300.0, 900.0), 0.001), ((300.0, 800.0), None)]:
        single_module._record_bracket(root, bracket, criterion)

    def gather(working_directory):
        if "800.00" in working_directory:
            raise FileNotFoundError(working_directory)  # the last bracket has not produced output yet
        t_high = 1000.0 if "1000.00" in working_directory else 900.0
        return sweep(300.0, t_high, 0.03 if t_high == 1000.0 else 0.0)

    monkeypatch.setattr(plotting_module, "gather_calphy_results_detailed", gather)
    return root


def test_one_panel_per_bracket_widest_first(root):
    fig, axes = plot_forward_backward(root)
    assert axes.shape == (1, 3)
    titles = [ax.get_title() for ax in axes[0]]
    assert titles[0].startswith("300-1000 K")
    assert titles[1].startswith("300-900 K")
    assert titles[2] == "300-800 K (no output yet)"


def test_title_carries_the_criterion(root):
    _, axes = plot_forward_backward(root)
    assert "criterion=3.000e-02" in axes[0][0].get_title()
    assert "criterion=0.000e+00" in axes[0][1].get_title()


def test_a_sweep_without_a_dissipation_says_so_in_the_title(root, monkeypatch):
    monkeypatch.setattr(plotting_module, "gather_calphy_results_detailed", lambda directory: sweep(300.0, 1000.0, np.nan))
    _, axes = plot_forward_backward(root, brackets=[(300.0, 1000.0)])
    assert axes[0][0].get_title() == "300-1000 K, no dissipation yet"


def test_both_sweeps_are_drawn_against_temperature(root):
    _, axes = plot_forward_backward(root)
    lines = axes[0][0].get_lines()
    assert [line.get_label() for line in lines] == ["forward", "backward"]
    forward_t = lines[0].get_xdata()
    assert forward_t[0] == pytest.approx(300.0) and forward_t[-1] == pytest.approx(1000.0)


def test_chosen_brackets_only(root):
    _, axes = plot_forward_backward(root, brackets=[(300.0, 900.0)])
    assert axes.shape == (1, 1)


def test_no_brackets_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="No brackets"):
        plot_forward_backward(str(tmp_path / "empty"))


def test_criteria_vs_concentration_one_curve_per_t_high_and_the_tolerance():
    history = pd.DataFrame({
        "c": [0.0, 0.1, 0.2, 0.1, 0.2, 0.2],
        "t_high": [1000.0, 1000.0, 1000.0, 900.0, 900.0, 800.0],
        "criterion": [0.0004, 0.002, 0.04, 0.0003, 0.0004, np.nan],
    })
    _, ax = plot_criteria_vs_concentration(history, tolerance=0.005)
    labels = [line.get_label() for line in ax.get_lines()]
    assert labels == ["1000 K", "900 K", "tolerance 0.005"]   # 800 K has no finished bracket
    assert ax.get_yscale() == "log"


def test_criteria_vs_concentration_without_finished_brackets_is_an_error():
    with pytest.raises(ValueError, match="No finished brackets"):
        plot_criteria_vs_concentration(pd.DataFrame({"c": [0.1], "t_high": [1000.0], "criterion": [np.nan]}))


def test_a_running_bracket_gets_an_empty_panel(root, monkeypatch):
    running = pd.DataFrame([{"forward_energy_diff": None, "backward_energy_diff": None}])
    monkeypatch.setattr(plotting_module, "gather_calphy_results_detailed", lambda directory: running)
    _, axes = plot_forward_backward(root, brackets=[(300.0, 1000.0)])
    assert axes[0][0].get_title() == "300-1000 K (running)" and not axes[0][0].lines


def test_criteria_without_a_tolerance_have_no_tolerance_line():
    history = pd.DataFrame({"c": [0.0, 0.1], "t_high": [1000.0, 1000.0], "criterion": [0.001, 0.02]})
    _, without = plot_criteria_vs_concentration(history)
    _, with_line = plot_criteria_vs_concentration(history, tolerance=0.005)
    assert len(without.lines) == 1 and len(with_line.lines) == 2
