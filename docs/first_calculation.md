# First calculation

The Helmholtz free energy of fcc aluminium at 300 K, by thermodynamic integration with calphy. It takes about a minute on one core.

## 1. Structure and potential

```python
from ase.build import bulk
from lammpsparser import get_potential_by_name

structure = bulk("Al", cubic=True).repeat(3)    # 108 atoms
potential_df = get_potential_by_name("1999--Mishin-Y--Al--LAMMPS--ipr1").to_frame().transpose()
```

## 2. Parameters

A plain dictionary with [calphy's input parameters](https://calphy.org):

```python
parameters = {
    "mode": "fe",                        # free energy at one temperature
    "temperature": 300,                  # K
    "pressure": 0,
    "reference_phase": "solid",          # or "liquid"
    "n_equilibration_steps": 2500,
    "n_switching_steps": 2500,
    "n_print_steps": 1000,
    "equilibration_control": "nose-hoover",
    "file_format": "lammps-data",
    "execution_mode": "library",         # LAMMPS through pylammpsmpi
    "queue": {"cores": 1, "scheduler": "local"},
}
```

## 3. Run it

```python
from phase_diagram_workflows.free_energies.ti_calculator import calc_free_energy_with_calphy

calculation, results = calc_free_energy_with_calphy(
    input_structure=structure,
    potential_df=potential_df,
    calphy_parameters=parameters,
    working_directory="al_300K",
)
print(results[["temperature", "free_energy", "dissipation"]])
```

`results` is a pandas table with one row. `free_energy` is in eV/atom; `dissipation` is the energy lost in the
switching and is close to zero when the switching was slow enough. All files of calphy are in `al_300K`.

:::{note}
The step counts are small so that the example is fast. For production, use a larger cell and many more
steps, and check that the result no longer changes.
:::

## 4. Read it again later

The results stay on disk. In a new session:

```python
from phase_diagram_workflows.free_energies.ti_calculator import gather_calphy_results_detailed

results = gather_calphy_results_detailed("al_300K")
```

## Where to go next

- A whole temperature range in one run: [Free energies](guides/free_energies.md)
- Several calculations at once, or on a cluster: [Running on a cluster](guides/cluster.md)
