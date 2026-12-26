# Composition scaling

Part of the atoms are gradually turned into another element, forward and backward, while Monte Carlo swaps sample which
atoms are the transformed ones. The result is the free-energy **difference** to the starting composition.

:::{important}
This mode needs a LAMMPS built from the `thermoatoms/lammps` fork (`"use_custom_lammps": True`). The LAMMPS from conda is not enough.
:::

Turn 5 of 256 Al atoms into Mg at 300 K:

```python
from ase.build import bulk
from lammpsparser import get_potential_by_name
from phase_diagram_workflows.free_energies.ti_calculator import calc_free_energy_with_calphy

structure = bulk("Al", cubic=True).repeat(4)    # 256 atoms
potential_df = get_potential_by_name("2009--Mendelev-M-I--Al-Mg--LAMMPS--ipr1").to_frame().transpose()

parameters = {
    "mode": "composition_scaling",
    "temperature": 300,
    "reference_phase": "solid",
    "reference_composition": 0.0,    # Mg fraction of the starting structure
    "composition_scaling": {"output_chemical_composition": {"Al": 251, "Mg": 5}},
    "monte_carlo": {"n_steps": 20, "n_swaps": 20, "use_custom_lammps": True},
    "n_equilibration_steps": 5000,
    "n_switching_steps": 5000,
    "n_print_steps": 500,
    "equilibration_control": "nose-hoover",
    "file_format": "lammps-data",
    "execution_mode": "library",
    "queue": {"cores": 1, "scheduler": "local"},
}
calculation, results = calc_free_energy_with_calphy(structure, potential_df, parameters, "al_to_mg")
```

The columns to look at, in eV/atom:

| Column | Meaning |
|---|---|
| `delta_free_energy` | difference to the starting composition, without ideal mixing |
| `delta_free_energy_with_ideal_entropy` | the same with the ideal-mixing term |
| `dissipation` | close to zero when the switching was slow enough |

There is no `free_energy` column. For an absolute value, compute the free energy of the starting structure with `mode="fe"`
at the same temperature and pressure, and add the difference.

## Notebook

[Composition scaling of Al-Mg](../notebooks/Al_composition_scaling_demo.ipynb), with the plot of the two sweeps and the
settings for converged values.
