"""
Unit tests for `collect_ts_results` in phase_diagram_workflows.free_energies.ts_convergence.results.

`gather_calphy_results_detailed` is stubbed with a synthetic sweep; the bracket log is the real one, written by
`_record_bracket`, and the calphy input and structure files are small real files in a temporary directory.
"""

import numpy as np
import pandas as pd
import pytest
import yaml

import phase_diagram_workflows.free_energies.ts_convergence.results as results_module
import phase_diagram_workflows.free_energies.ts_convergence.single as single_module
from phase_diagram_workflows.free_energies.ts_convergence.results import collect_ts_results

TEMPERATURE = np.linspace(300.0, 1000.0, 11)


def write_bracket(root, bracket, criterion, with_output=True):
    single_module._record_bracket(str(root), bracket, criterion)
    if not with_output:
        return
    folder = root / f"T_{bracket[0]:.2f}_{bracket[1]:.2f}"
    folder.mkdir(parents=True)
    (folder / "input_file.yaml").write_text(yaml.safe_dump({"calculations": [{
        "pair_coeff": ["* * potential.yace Al Mg"], "n_switching_steps": 140000, "md": {"seed": 6919},
    }]}))
    (folder / "input_structure.data").write_text("Start File for LAMMPS\n\n5324 atoms\n2 atom types\n")


@pytest.fixture(autouse=True)
def stub_gather(monkeypatch):
    def gather(working_directory):
        return pd.DataFrame([{
            "pressure": 0.0,
            "composition": {"Al": 1.0, "Mg": 0.0},
            "temperature": TEMPERATURE,
            "free_energy": -3.6 - 0.001 * (TEMPERATURE - 300.0),
            "free_energy_error": np.zeros_like(TEMPERATURE),
        }])

    monkeypatch.setattr(results_module, "gather_calphy_results_detailed", gather)


def test_finished_phase_is_saved_at_full_resolution_with_what_belongs_to_it(tmp_path):
    root = tmp_path / "run" / "FCC"
    write_bracket(root, (300.0, 1000.0), 0.0005)
    summary = collect_ts_results({"FCC": root}, tolerance=0.001, output_directory=tmp_path / "out")

    assert summary.loc[0, "finished"]
    saved = pd.read_pickle(tmp_path / "out" / "FCC_free_energy.pkl")
    assert list(saved.columns) == ["temperature", "free_energy", "free_energy_error"]
    assert len(saved) == len(TEMPERATURE)
    assert saved.attrs["n_atoms"] == 5324
    assert saved.attrs["composition"] == {"Al": 1.0, "Mg": 0.0}
    assert saved.attrs["criterion"] == 0.0005
    assert (saved.attrs["t_low"], saved.attrs["t_high"]) == (300.0, 1000.0)
    assert saved.attrs["seed"] == 6919
    assert saved.attrs["n_switching_steps"] == 140000


def test_unfinished_phase_is_skipped_and_reported(tmp_path):
    root = tmp_path / "run" / "Gamma"
    write_bracket(root, (300.0, 1000.0), None, with_output=False)   # submitted, no criterion yet
    summary = collect_ts_results({"Gamma": root}, tolerance=float("inf"), output_directory=tmp_path / "out")

    assert not summary.loc[0, "finished"]
    assert summary.loc[0, "pickle"] is None
    assert not (tmp_path / "out" / "Gamma_free_energy.pkl").exists()


def test_bracket_above_the_tolerance_does_not_count(tmp_path):
    root = tmp_path / "run" / "Beta"
    write_bracket(root, (300.0, 900.0), 0.01)
    summary = collect_ts_results({"Beta": root}, tolerance=0.001, output_directory=tmp_path / "out")
    assert not summary.loc[0, "finished"]


def test_several_phases_one_call_and_rerun_overwrites(tmp_path):
    roots = {}
    for name, criterion in [("FCC", 0.0005), ("HCP", 0.0008)]:
        roots[name] = tmp_path / "run" / name
        write_bracket(roots[name], (300.0, 1000.0), criterion)
    for _ in range(2):
        summary = collect_ts_results(roots, tolerance=float("inf"), output_directory=tmp_path / "out")
    assert list(summary["phase"]) == ["FCC", "HCP"]
    assert summary["finished"].all()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["FCC_free_energy.pkl", "HCP_free_energy.pkl", "free_energy_summary.csv"]


def test_phase_name_is_kept_apart_from_the_entry_name(tmp_path):
    roots = {}
    for name in ["c_0d0500", "c_0d1000"]:
        roots[name] = tmp_path / "run" / name
        write_bracket(roots[name], (300.0, 1000.0), 0.0005)
    collect_ts_results(roots, tolerance=float("inf"), output_directory=tmp_path / "out", phase="FCC")

    saved = pd.read_pickle(tmp_path / "out" / "c_0d1000_free_energy.pkl")
    assert saved.attrs["phase"] == "FCC"
    assert saved.attrs["name"] == "c_0d1000"


def test_without_a_phase_each_entry_is_its_own_phase(tmp_path):
    root = tmp_path / "run" / "FCC"
    write_bracket(root, (300.0, 1000.0), 0.0005)
    collect_ts_results({"FCC": root}, tolerance=float("inf"), output_directory=tmp_path / "out")

    saved = pd.read_pickle(tmp_path / "out" / "FCC_free_energy.pkl")
    assert saved.attrs["phase"] == saved.attrs["name"] == "FCC"


def test_a_pickle_that_no_longer_meets_the_tolerance_is_removed(tmp_path):
    root = tmp_path / "run" / "c_0d1000"
    write_bracket(root, (300.0, 1000.0), 0.002)
    summary = collect_ts_results({"c_0d1000": root}, tolerance=0.005, output_directory=tmp_path / "out")
    pickle_path = tmp_path / "out" / "c_0d1000_free_energy.pkl"
    assert pickle_path.exists() and not summary.loc[0, "stale_removed"]

    summary = collect_ts_results({"c_0d1000": root}, tolerance=0.001, output_directory=tmp_path / "out")
    assert not summary.loc[0, "finished"]
    assert summary.loc[0, "stale_removed"]
    assert not pickle_path.exists()


def test_only_the_pickles_of_the_collected_entries_are_touched(tmp_path):
    (tmp_path / "out").mkdir()
    other = tmp_path / "out" / "c_0d4340_free_energy.pkl"      # e.g. the copy of the stoichiometric run
    pd.DataFrame({"temperature": [300.0]}).to_pickle(other)
    root = tmp_path / "run" / "c_0d1000"
    write_bracket(root, (300.0, 1000.0), 0.002)
    collect_ts_results({"c_0d1000": root}, tolerance=0.001, output_directory=tmp_path / "out")
    assert other.exists()


def test_summary_csv_has_one_row_per_pickle_in_the_folder(tmp_path):
    roots = {}
    for name, criterion in [("c_0d0500", 0.0005), ("c_0d1000", 0.002)]:
        roots[name] = tmp_path / "run" / name
        write_bracket(roots[name], (300.0, 1000.0), criterion)
    collect_ts_results(roots, tolerance=float("inf"), output_directory=tmp_path / "out", phase="FCC")

    summary = pd.read_csv(tmp_path / "out" / "free_energy_summary.csv")
    assert list(summary["name"]) == ["c_0d0500", "c_0d1000"]
    assert set(summary["phase"]) == {"FCC"}
    assert list(summary["criterion"]) == [0.0005, 0.002]
    assert set(summary["t_high"]) == {1000.0}
    assert set(summary["tolerance"]) == {float("inf")}
    assert (summary["pickle"] == ["c_0d0500_free_energy.pkl", "c_0d1000_free_energy.pkl"]).all()


def test_summary_follows_the_files_when_a_pickle_is_removed_or_copied_in(tmp_path):
    roots = {}
    for name in ["c_0d0500", "c_0d1000"]:
        roots[name] = tmp_path / "run" / name
        write_bracket(roots[name], (300.0, 1000.0), 0.002)
    collect_ts_results(roots, tolerance=float("inf"), output_directory=tmp_path / "out")
    copied = pd.read_pickle(tmp_path / "out" / "c_0d0500_free_energy.pkl")      # e.g. the copy of a stoichiometric run
    copied.attrs["composition"] = {"Al": 0.4, "Mg": 0.6}
    copied.attrs["name"] = "c_0d6000"
    copied.to_pickle(tmp_path / "out" / "c_0d6000_free_energy.pkl")

    collect_ts_results(roots, tolerance=0.001, output_directory=tmp_path / "out")      # both are above it now
    summary = pd.read_csv(tmp_path / "out" / "free_energy_summary.csv")
    assert list(summary["name"]) == ["c_0d6000"]
    assert summary.loc[0, "c_Mg"] == 0.6


def test_summary_says_which_criterion_a_pickle_was_judged_by(tmp_path):
    root = tmp_path / "run" / "new"
    write_bracket(root, (300.0, 1000.0), 0.0005)
    collect_ts_results({"new": root}, tolerance=float("inf"), output_directory=tmp_path / "out")
    old = pd.read_pickle(tmp_path / "out" / "new_free_energy.pkl")
    old.attrs["name"] = "old"
    del old.attrs["criterion_kind"]                                   # a pickle from before the switch
    old.to_pickle(tmp_path / "out" / "old_free_energy.pkl")

    table = results_module.write_free_energy_summary(tmp_path / "out").set_index("name")
    assert table.loc["new", "criterion_kind"] == "ts_dissipation"
    assert table.loc["old", "criterion_kind"] == "closure"


def test_summary_of_an_empty_folder_has_the_columns(tmp_path):
    from phase_diagram_workflows.free_energies.ts_convergence.results import write_free_energy_summary
    table = write_free_energy_summary(tmp_path / "empty")
    assert len(table) == 0 and "t_high" in table.columns
    assert (tmp_path / "empty" / "free_energy_summary.csv").exists()


def test_number_of_atoms_is_unknown_without_a_structure_file_or_an_atoms_line(tmp_path):
    assert results_module._count_atoms(str(tmp_path)) is None
    (tmp_path / "input_structure.data").write_text("Start File for LAMMPS\n\n2 atom types\n")
    assert results_module._count_atoms(str(tmp_path)) is None
