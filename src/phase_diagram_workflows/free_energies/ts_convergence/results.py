"""Collect the free energy of finished temperature-scaling runs: one pickle per phase, plus a table of what was found.

Reads only what is on disk (``bracket_log.csv`` and the calphy output of the finished bracket), so it can be called
at any time, from a notebook or a workflow, and as often as wanted. The full calphy output stays where it is.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Dict, Mapping, Optional

import pandas as pd
import yaml

from phase_diagram_workflows.free_energies.ti_calculator import gather_calphy_results_detailed
from phase_diagram_workflows.free_energies.ts_convergence.base import pick_best_converged_bracket
from phase_diagram_workflows.free_energies.ts_convergence.single import (
    _bracket_working_directory,
    load_bracket_history,
)

PICKLE_SUFFIX = "_free_energy.pkl"
SUMMARY_FILENAME = "free_energy_summary.csv"


def _read_calculation_input(bracket_directory: str) -> Dict[str, Any]:
    with open(os.path.join(bracket_directory, "input_file.yaml")) as handle:
        return yaml.safe_load(handle)["calculations"][0]


def _count_atoms(bracket_directory: str) -> Optional[int]:
    """Number of atoms in the structure calphy was given (the ``N atoms`` line of its lammps data file)."""
    path = os.path.join(bracket_directory, "input_structure.data")
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        for line in handle:
            if line.split()[1:2] == ["atoms"]:
                return int(line.split()[0])
    return None


def write_free_energy_summary(output_directory: str) -> pd.DataFrame:
    """Write ``free_energy_summary.csv``: one row per free-energy pickle in `output_directory`, read from the pickle's attrs.

    The table is built from the files that are there, so it cannot disagree with them: a pickle removed because its
    concentration no longer meets the tolerance has no row, and a pickle copied in from another notebook has one.
    Files without the attrs of ``collect_ts_results`` are skipped. Rows are sorted by the Mg fraction.

    Columns: ``name``, ``phase``, ``c_Mg``, ``n_atoms``, ``t_low``, ``t_high`` (the bracket the pickle holds),
    ``criterion`` and ``criterion_kind`` (``ts_dissipation``, or ``closure`` for older pickles), ``tolerance`` (the one it was judged against), ``n_switching_steps``, ``seed``, ``pressure``,
    ``potential``, ``pickle`` (file name) and ``results_directory`` (the full calphy output).

    Parameters
    ----------
    output_directory : str
        Folder with the ``*_free_energy.pkl`` files; the CSV is written there.

    Returns
    -------
    pd.DataFrame
        The table that was written (empty, with the columns, if there are no pickles).
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(output_directory, "*" + PICKLE_SUFFIX))):
        attrs = pd.read_pickle(path).attrs
        if "t_low" not in attrs or "composition" not in attrs:
            continue
        rows.append({
            "name": attrs.get("name", os.path.basename(path)[: -len(PICKLE_SUFFIX)]),
            "phase": attrs.get("phase"),
            "c_Mg": attrs["composition"].get("Mg", 0.0),
            "n_atoms": attrs.get("n_atoms"),
            "t_low": attrs["t_low"],
            "t_high": attrs["t_high"],
            "criterion": attrs.get("criterion"),
            "criterion_kind": attrs.get("criterion_kind", "closure"),      # pickles from before the switch hold the closure
            "tolerance": attrs.get("tolerance"),
            "n_switching_steps": attrs.get("n_switching_steps"),
            "seed": attrs.get("seed"),
            "pressure": attrs.get("pressure"),
            "potential": " ".join(attrs["potential"]) if isinstance(attrs.get("potential"), (list, tuple)) else attrs.get("potential"),
            "pickle": os.path.basename(path),
            "results_directory": attrs.get("results_directory"),
        })
    table = pd.DataFrame(rows, columns=[
        "name", "phase", "c_Mg", "n_atoms", "t_low", "t_high", "criterion", "criterion_kind", "tolerance",
        "n_switching_steps", "seed", "pressure", "potential", "pickle", "results_directory",
    ]).sort_values("c_Mg", kind="stable").reset_index(drop=True)
    os.makedirs(output_directory, exist_ok=True)
    temporary = os.path.join(output_directory, SUMMARY_FILENAME + ".tmp")
    table.to_csv(temporary, index=False)
    os.replace(temporary, os.path.join(output_directory, SUMMARY_FILENAME))
    return table


def collect_ts_results(
    phase_roots: Mapping[str, str],
    tolerance: float,
    output_directory: str,
    phase: Optional[str] = None,
) -> pd.DataFrame:
    """Save temperature and free energy of the finished bracket of every phase, one pickle each.

    For each phase the bracket that meets ``tolerance`` (see ``pick_best_converged_bracket``) is read with
    ``gather_calphy_results_detailed`` and written to ``<output_directory>/<phase>_free_energy.pkl`` as a DataFrame with
    the columns ``temperature`` [K], ``free_energy`` and ``free_energy_error`` [eV/atom] at full resolution.
    ``DataFrame.attrs["phase"]`` is the name of the phase (`phase`, or the entry's name if `phase` is not given) and
    ``DataFrame.attrs["name"]`` the entry's name, so a series of concentrations of one phase can be told apart and put together.
    What belongs to it (composition, number of atoms, bracket, criterion, tolerance, potential, pressure, switching
    steps, seed and the folder of the full output) is in ``DataFrame.attrs``, which pickling keeps.
    A phase without a finished bracket is skipped, and says so in the returned table. Its pickle from an earlier call
    (written when a bracket met a different tolerance) is removed, so that a leftover is never mistaken for a result at
    the current tolerance; the table's ``stale_removed`` says whether that happened.
    ``free_energy_summary.csv`` in `output_directory` is rewritten at the end (``write_free_energy_summary``).

    Parameters
    ----------
    phase_roots : Mapping[str, str]
        Phase name -> the folder of its temperature-scaling run (the ``working_directory_root`` of the
        ``refine_temperature_bracket_*`` functions, with ``bracket_log.csv`` in it).
    tolerance : float
        A bracket is finished when its criterion is below this (``float("inf")``: the first bracket is).
    output_directory : str
        Where the pickles go; created if missing.
    phase : Optional[str], optional
        The phase all entries belong to (e.g. "Liquid" for entries named by concentration). Default: each entry is its own phase.

    Returns
    -------
    pd.DataFrame
        One row per phase: ``phase``, ``finished``, ``t_low``, ``t_high``, ``criterion``, ``pickle`` (the file written,
        or None).
    """
    os.makedirs(output_directory, exist_ok=True)
    rows = []
    for name, root in phase_roots.items():
        _, criteria = load_bracket_history(str(root))
        finished = pick_best_converged_bracket(criteria, tolerance)
        if finished is None:
            stale = os.path.join(output_directory, name + PICKLE_SUFFIX)
            stale_removed = os.path.exists(stale)
            if stale_removed:
                os.remove(stale)
            rows.append({
                "phase": name, "finished": False, "t_low": None, "t_high": None, "criterion": None, "pickle": None,
                "stale_removed": stale_removed,
            })
            continue

        t_low, t_high = finished
        bracket_directory = _bracket_working_directory(str(root), t_low, t_high)
        result = gather_calphy_results_detailed(bracket_directory).iloc[0]
        calculation = _read_calculation_input(bracket_directory)

        free_energy = pd.DataFrame({
            "temperature": result["temperature"],
            "free_energy": result["free_energy"],
            "free_energy_error": result["free_energy_error"],
        })
        free_energy.attrs = {
            "phase": phase if phase is not None else name,
            "name": name,
            "composition": {str(element): float(fraction) for element, fraction in result["composition"].items()},
            "n_atoms": _count_atoms(bracket_directory),
            "t_low": t_low,
            "t_high": t_high,
            "criterion": float(criteria[finished]),
            "criterion_kind": "ts_dissipation",
            "tolerance": tolerance,
            "pressure": result["pressure"],
            "potential": calculation["pair_coeff"],
            "n_switching_steps": calculation["n_switching_steps"],
            "seed": calculation["md"].get("seed"),
            "results_directory": bracket_directory,
        }
        pickle_path = os.path.join(output_directory, name + PICKLE_SUFFIX)
        free_energy.to_pickle(pickle_path)
        rows.append({
            "phase": name, "finished": True, "t_low": t_low, "t_high": t_high,
            "criterion": float(criteria[finished]), "pickle": pickle_path, "stale_removed": False,
        })
    write_free_energy_summary(output_directory)
    return pd.DataFrame(rows)
