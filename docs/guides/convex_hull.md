# Convex hull

Which compounds of two elements are stable at 0 K according to your potential? This workflow fetches the known structures from the
[Materials Project](https://next-gen.materialsproject.org), relaxes each with the potential, and draws the convex hull of the
mixing energies. You need a (free) [API key](https://next-gen.materialsproject.org/api) of the Materials Project, here in the
environment variable `MP_API_KEY`.

## 1. Structures and energies

```python
import os

from executorlib import SlurmClusterExecutor
from lammpsparser import get_potential_by_name
from phase_diagram_workflows.phase_diagram.convex_hull import analyze_convex_hull, fetch_structures_and_energies

potential_df = get_potential_by_name("1998--Liu-X-Y--Al-Mg--LAMMPS--ipr1").to_frame().transpose()
# every line of the potential's Config has to end with a newline
potential_df["Config"] = potential_df["Config"].apply(lambda lines: [line.rstrip("\n") + "\n" for line in lines])

structures_df = fetch_structures_and_energies(
    elements=["Al", "Mg"],
    api_key=os.environ["MP_API_KEY"],
    potential_df=potential_df,
    outer_executor_cls=SlurmClusterExecutor,
    outer_resource_dict={"queue": "my_queue", "cores": 1, "run_time_max": 1200},
    inner_resource_dict={"cores": 1, "threads_per_core": 2},
    inner_max_workers=64,                          # structures relaxed at the same time
    cache_directory="cache_convex_hull",
    pysqa_config_directory="/path/to/your/queues",  # the queue templates of your cluster
)
```

This is one SLURM job for all structures: inside it, a second executor spreads them over the cores.

## 2. Hull and plot

```python
fig, hull = analyze_convex_hull(structures_df, element="Mg")
fig.show()
```

`hull` is the table of the stable structures. Useful options:

- `backend="matplotlib"`: a static figure instead of the interactive one (then it returns `fig, ax, hull`)
- `dft_energy_col="formation_energy_per_atom"`: draw the DFT hull of the Materials Project on top
- `yrange=(-0.05, 0.15)`: limit the energy axis if a few badly described structures stretch it

Structures that are not in the Materials Project can be added with `extra_structures`, see
{py:func}`~phase_diagram_workflows.phase_diagram.convex_hull.fetch_structures_and_energies`.

## Notebook

[Al-Mg hull with the DFT comparison](../notebooks/ConvexHull_MaterialsProject.ipynb)
