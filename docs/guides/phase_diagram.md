# Phase diagram

Combines the results of the other workflows into a temperature-composition phase diagram, with
[landau](https://github.com/eisenforschung/landau). It needs, for every phase:

| Phase | Needs | Function |
|---|---|---|
| a compound or pure crystal, with point defects | one free-energy file and the defect results | `build_defected_phase` |
| a phase known at several compositions, such as the liquid | one free-energy file per composition | `build_interpolated_phase` |

- **Free-energy files** (`<phase>_free_energy.pkl`) come from `collect_ts_results`, see
  [Temperature-scaling convergence](ts_convergence.md).
- **Defect results** are a folder with `Vacancy/`, `Substitutional/` and `Interstitial/`, see step 4 of
  [Point defects](point_defects.md).

Use the same potential for everything, and one that has both elements, also for the pure phases: the free-energy file of a pure
Al crystal has to say that its Mg fraction is 0, and a run with an Al-only potential does not know about Mg.

## Build the phases

```python
from phase_diagram_workflows.phase_diagram.point_defect_phase_diagram import (
    build_defected_phase,
    build_interpolated_phase,
    compute_phase_diagram,
    temperature_range,
)

fcc = build_defected_phase(
    host_pickle="free_energies/Al_free_energy.pkl", defects_folder="Al_fcc", name="fcc", solute="Mg")
liquid_files = [f"free_energies/liquid_{x}_free_energy.pkl" for x in ("0.0", "0.1", "0.2", "0.3")]
liquid = build_interpolated_phase(liquid_files, name="liquid", solute="Mg")
```

## Compute it

```python
import numpy as np

print(temperature_range(liquid_files))    # outside this range landau extrapolates
diagram = compute_phase_diagram(
    [fcc, liquid], temperatures=np.linspace(600, 1000, 41), cache_path="phase_diagram.pkl")
```

The table is saved in `cache_path` and read from there the next time. **Delete that file to compute it again**, for example after
changing a phase.

With an `executor_spec` it runs as a job and the call returns `None`; call again later to get the table. If the job
failed, delete `phase_diagram.pkl.submitted` before submitting again.

## Plot it

```python
from landau.plot import plot_phase_diagram

plot_phase_diagram(diagram.query("stable"), element="Mg")
```
