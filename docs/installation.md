# Installation

You need Python 3.12 or newer. LAMMPS and the library of interatomic potentials come from conda, so the easiest way is to
start from the conda environment in the repository:

```bash
git clone https://github.com/prabhath-c/phase_diagram_workflows.git
cd phase_diagram_workflows
conda env create -n phase_diagrams -f .ci_support/environment.yml
conda activate phase_diagrams
pip install -e ".[executor,atomistics,materials_project,plotting,point_defects]"
```

`-e` installs the package from the folder you cloned: after a `git pull` you have the new version without installing again.

:::{note}
Keep the path of the environment shorter than 90 characters. With a longer one, LAMMPS on more than one core can crash with
"path for conda-forge's environment with rdma-core cannot be longer than 90 characters".
:::

## Optional extras

The names in square brackets are optional. Leave out what you do not need.

| Extra | Needed for |
|---|---|
| `executor` | executorlib (jobs) and pylammpsmpi (LAMMPS as a library) |
| `atomistics` | relaxations, defect energies and the energies of the convex hull |
| `materials_project` | structures from the Materials Project |
| `plotting` | all plots |
| `point_defects` | symmetry-unique sites (spglib) |

## Check the installation

```bash
python -c "from phase_diagram_workflows.free_energies import calc_free_energy_with_calphy; from lammps import lammps; print('ok')"
```

## Interatomic potentials

The functions take a potential as a one-row pandas table in the format of pyiron. For a potential of the
[NIST repository](https://www.ctcms.nist.gov/potentials/), `lammpsparser` finds it by name in the conda package `iprpy-data`
(part of the environment above):

```python
from lammpsparser import get_potential_by_name

potential_df = get_potential_by_name("1999--Mishin-Y--Al--LAMMPS--ipr1").to_frame().transpose()
```

It looks in the active conda environment. If a notebook kernel was started without activating the environment, set the
variable `CONDA_PREFIX` to the folder of the environment first.
