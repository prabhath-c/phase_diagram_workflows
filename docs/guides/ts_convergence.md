# Temperature-scaling convergence

A temperature-scaling run over a range (a *bracket*) is only valid if its heating and cooling sweeps agree. These functions
run a bracket, compare the disagreement (the *criterion*, in eV/atom) with a *tolerance*, and narrow the bracket
until it is met.

## Which function?

| You want | Function |
|---|---|
| to look at every bracket yourself and call again | `refine_temperature_bracket_manually` |
| to submit all brackets at the start, each waiting for the one before | `refine_temperature_bracket_with_chain` |
| to submit once; every job submits the next bracket if it is needed | `refine_temperature_bracket_with_resubmission` |
| the last one for many structures of a phase, with one tolerance found from the data | `refine_many_structures_with_discovered_tolerance` |

If unsure, use the resubmission: it only runs brackets that are needed, and on a cluster you can close the notebook.

## One structure

`structure` and `potential_df` are those of the [first calculation](../first_calculation.md), `parameters` those of the
`"ts"` mode in [Free energies](free_energies.md).

```python
from executorlib import SingleNodeExecutor
from phase_diagram_workflows.free_energies.ts_convergence.single import (
    current_bracket_resource_dict,
    refine_temperature_bracket_with_resubmission,
)
from phase_diagram_workflows.utils.executor_spec import ExecutorSpec

spec = ExecutorSpec(SingleNodeExecutor, {"max_cores": 1, "hostname_localhost": True, "cache_directory": "ts_cache"})
bracket = (300.0, 500.0)
folder = "ts_run/Al"

executor = spec.create()
future = executor.submit(
    refine_temperature_bracket_with_resubmission,
    resource_dict=current_bracket_resource_dict(folder, bracket, spec),
    input_structure=structure,
    calphy_parameters=parameters,
    potential_df=potential_df,
    executor_spec=spec,
    working_directory_root=folder,
    initial_bracket=bracket,
    tolerance=0.002,       # eV/atom
    step_upper=50.0,       # lower the upper temperature by 50 K when it did not converge
    max_iterations=3,
)
print(future.result())
executor.shutdown()
```

`status` in the result is `"converged"`, `"limit_reached"` (`max_iterations` used up) or `"exhausted"` (nothing left to
narrow), among others: see {py:func}`~phase_diagram_workflows.free_energies.ts_convergence.single.refine_temperature_bracket_with_resubmission`.

Every bracket is a row of `bracket_log.csv` in the folder. Calling again with the same arguments continues from there;
do so only when no job of this structure is queued or running.

## Look at the sweeps

```python
from phase_diagram_workflows.free_energies.ts_convergence.plotting import plot_forward_backward

fig, axes = plot_forward_backward(folder)
```

## Collect the free energies

`collect_ts_results` reads the finished bracket of every phase and writes `<phase>_free_energy.pkl`, the input of the
[phase diagram](phase_diagram.md):

```python
from phase_diagram_workflows.free_energies.ts_convergence.results import collect_ts_results

collect_ts_results({"Al": folder}, tolerance=0.002, output_directory="free_energies")
```

## Notebooks

- [Overview](../notebooks/ts_convergence/README.md)
- [Manual](../notebooks/ts_convergence/single/manual.ipynb)
- [Dependency chain](../notebooks/ts_convergence/single/chain.ipynb)
- [Resubmission](../notebooks/ts_convergence/single/resubmission.ipynb)
- [Many structures, one tolerance](../notebooks/ts_convergence/many/discovered_tolerance.ipynb)
