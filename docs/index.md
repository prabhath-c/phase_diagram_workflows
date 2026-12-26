# Phase Diagram Workflows

Python workflows for free energies, point defects and phase diagrams of alloys, built on
[calphy](https://calphy.org), LAMMPS, [executorlib](https://github.com/pyiron/executorlib) and
[landau](https://github.com/eisenforschung/landau).

You give a structure and an interatomic potential. The same function calls run in a notebook, on one node, or as SLURM
jobs, and results are kept as files, so an interrupted calculation can be continued.

**New here?** [Install](installation.md) the package, then run the [first calculation](first_calculation.md).

| You want | Guide |
|---|---|
| the free energy of a structure, at one temperature or over a range | [Free energies](guides/free_energies.md) |
| a temperature range in which the crystal stays stable | [Temperature-scaling convergence](guides/ts_convergence.md) |
| the free-energy change when atoms are turned into another element | [Composition scaling](guides/composition_scaling.md) |
| vacancies, substitutions, interstitials and their formation energies | [Point defects](guides/point_defects.md) |
| the stable compounds at 0 K | [Convex hull](guides/convex_hull.md) |
| a temperature-composition phase diagram, with point defects | [Phase diagram](guides/phase_diagram.md) |
| any of this as jobs on a cluster | [Running on a cluster](guides/cluster.md) |

```{toctree}
:hidden:
:caption: Getting started

installation
first_calculation
```

```{toctree}
:hidden:
:caption: Guides

guides/free_energies
guides/ts_convergence
guides/composition_scaling
guides/point_defects
guides/convex_hull
guides/phase_diagram
guides/cluster
```

```{toctree}
:hidden:
:caption: Reference

examples
api
```
