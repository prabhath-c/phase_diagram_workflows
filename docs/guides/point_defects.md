# Point defects

From a crystal to the formation energy of every vacancy, substitution and interstitial. The steps build on each other:

1. relax the unit cell and the pure elements
2. find the symmetry-unique sites
3. find a supercell that is large enough
4. calculate all formation energies
5. plot them

The example is Mg in fcc Al. Without an `executor_spec`, as here, everything runs in the notebook;
[Running on a cluster](cluster.md) shows how to submit the same calls as jobs.

## 1. Relax

```python
from ase.build import bulk
from lammpsparser import get_potential_by_name
from phase_diagram_workflows.defect_energies import relax_structures

potential_df = get_potential_by_name("2009--Mendelev-M-I--Al-Mg--LAMMPS--ipr1").to_frame().transpose()

relaxed = relax_structures(
    {"Al_fcc": bulk("Al", cubic=True), "Mg_hcp": bulk("Mg")},
    potential_df=potential_df,
    working_directory="defects/pristine",
)
unit_cell = relaxed.loc["Al_fcc", "structure"]
mu0 = {
    "Al": relaxed.loc["Al_fcc", "energy_per_atom"],
    "Mg": relaxed.loc["Mg_hcp", "energy_per_atom"],
}
```

`mu0` holds the energies per atom of the pure elements, against which the formation energies are measured. Cells are relaxed
isotropically; `anisotropic=True` also lets their shape change.

## 2. Find the sites

One representative per group of equivalent sites (an *orbit*) is enough:

```python
from phase_diagram_workflows.structures.point_defects import (
    discover_atomic_sublattices,
    discover_interstitial_sublattices,
)

atomic = discover_atomic_sublattices(unit_cell)
interstitial = discover_interstitial_sublattices(unit_cell)
print([orbit["label"] for orbit in atomic + interstitial])
```

## 3. Converge the supercell size

```python
from phase_diagram_workflows.defect_energies import converge_formation_energy, select_converged_size

sizes = converge_formation_energy(
    unit_cell=unit_cell,
    orbit=atomic[0],
    kind="vacancy",
    potential_df=potential_df,
    mu0=mu0,
    pinned_element="Al",
    swept_element="Mg",
    repeats=[2, 3, 4, 5],
    working_directory="defects/size_vacancy",
)
converged = select_converged_size(sizes, tolerance_meV=5.0)
print(converged)
```

`select_converged_size` returns the smallest cell that agrees with the largest one within the tolerance, or `None` if you
need larger cells.

## 4. Formation energies

```python
import os

from phase_diagram_workflows.defect_energies import calculate_formation_energies, save_defect_results

common = dict(
    unit_cell=unit_cell, repeat=converged["repeat"], potential_df=potential_df, mu0=mu0,
    pinned_element="Al", swept_element="Mg",
)
vacancies = calculate_formation_energies(
    orbits=atomic, kind="vacancy", working_directory="defects/vacancy", **common)
substitutions = calculate_formation_energies(
    orbits=atomic, kind="substitution", working_directory="defects/substitution", **common)
interstitials = calculate_formation_energies(
    orbits=interstitial, kind="interstitial", working_directory="defects/interstitial", **common)

# these folder and file names are the ones the phase diagram looks for
for folder in ("Vacancy", "Substitutional", "Interstitial"):
    os.makedirs(f"Al_fcc/{folder}", exist_ok=True)
save_defect_results(vacancies, "Al_fcc/Vacancy", "vacancy")
save_defect_results(substitutions, "Al_fcc/Substitutional", "substitutional")
save_defect_results(interstitials, "Al_fcc/Interstitial", "interstitial")
```

Every record gives the formation energy as a straight line in the chemical potential of the `swept_element`:
$E_f(\Delta\mu) = \mathrm{intercept} + \mathrm{slope} \cdot \Delta\mu$, in eV.

## 5. Plot

```python
from phase_diagram_workflows.defect_energies import load_phase_defect_results
from phase_diagram_workflows.phase_diagram.defect_diagram import defect_lines, plot_defect_phase_diagram

records = load_phase_defect_results("Al_fcc")
table = defect_lines(records, swept_element="Mg", shade_long_interstitials=True)
fig = plot_defect_phase_diagram(table, dmu_range=(-1.0, 0.5), phase="Al_fcc")
```

The same `table` is the input of the concentration plots in {py:mod}`phase_diagram_workflows.phase_diagram.defect_diagram`.
The saved results go into the [phase diagram](phase_diagram.md).

## Build defect structures yourself

To create single defects, or chains of them, and keep track of how each was made, use the `StructureContainer`:
[point-defect notebook](../notebooks/Al_point_defects_demo.ipynb).
