# Running on a cluster

Jobs are submitted with [executorlib](https://executorlib.readthedocs.io). There are two ways, depending on the function.

## Submit a single call

For `calc_free_energy_with_calphy`, submit the whole call to an executor. This runs three temperatures, two at a time, on the
computer you are on:

```python
from executorlib import SingleNodeExecutor
from phase_diagram_workflows.free_energies import calc_free_energy_with_calphy

with SingleNodeExecutor(max_workers=2, hostname_localhost=True) as executor:
    futures = [
        executor.submit(
            calc_free_energy_with_calphy,
            input_structure=structure,
            potential_df=potential_df,
            calphy_parameters={**parameters, "temperature": temperature},
            working_directory=f"al_{temperature}K",
        )
        for temperature in (300, 400, 500)
    ]
    tables = [future.result()[1] for future in futures]
```

`structure`, `potential_df` and `parameters` are those of the [first calculation](../first_calculation.md). Give every
calculation its own folder. For SLURM, use `SlurmClusterExecutor` instead, with the settings below.

To keep notes with a calculation, submit it with `metadata_dict`, for example `metadata_dict={"phase": "fcc"}`. executorlib
stores it with the finished job if the executor has a `cache_directory`:

```python
from executorlib import get_cache_data

for job in get_cache_data("executorlib_cache"):
    print(job["input_kwargs"].get("metadata_dict"))
```

A job with changed notes counts as a new one and runs again.

## Pass an `ExecutorSpec`

The longer workflows submit their own jobs. They take an `ExecutorSpec`: which executor, with which settings.

```python
from executorlib import SlurmClusterExecutor
from phase_diagram_workflows.utils import ExecutorSpec

spec = ExecutorSpec(SlurmClusterExecutor, {
    "cache_directory": "executorlib_cache",
    "pysqa_config_directory": "/path/to/your/queues",    # the queue templates of your cluster
    "resource_dict": {"queue": "my_queue", "run_time_max": 3600},    # seconds
})
```

Give it as `executor_spec=spec` to `relax_structures`, `converge_formation_energy`, `calculate_formation_energies`,
`compute_phase_diagram` and the `refine_*` functions with resubmission. The number of cores is set by the function where it
depends on the structure.

## Follow the jobs

With a SLURM executor these calls return as soon as the jobs are submitted, and you can close the notebook.

- **See the state**: `load_job_status` lists every job of a relaxation or defect calculation as queued, running, done or failed, with the error:

  ```python
  from phase_diagram_workflows.defect_energies import load_job_status

  load_job_status("defects/vacancy")
  ```

- **Wait in the notebook**: pass `follow=True` to the functions of `defect_energies`; they print every change.
- **Get the results**: call the same function again. What is finished is read from disk and not run again.

:::{warning}
Do not call again while jobs of the first call are still queued or running: they could be submitted twice.
:::
