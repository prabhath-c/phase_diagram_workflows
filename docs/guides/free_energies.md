# Free energies

`calc_free_energy_with_calphy` runs one calphy calculation. The `mode` in the parameters decides which:

| `mode` | Gives | `temperature` |
|---|---|---|
| `"fe"` | the free energy at one temperature | a number |
| `"ts"` | the free energy over a temperature range (temperature scaling) | `[t_low, t_high]` |
| `"composition_scaling"` | the free-energy difference to another composition, see [Composition scaling](composition_scaling.md) | a number |

The [first calculation](../first_calculation.md) shows the `"fe"` mode.

## A temperature range

Take the parameters of the first calculation and change two entries:

```python
parameters["mode"] = "ts"
parameters["temperature"] = [300, 500]

calculation, results = calc_free_energy_with_calphy(
    input_structure=structure,
    potential_df=potential_df,
    calphy_parameters=parameters,
    working_directory="al_300K_500K",
)
row = results.iloc[0]
row["temperature"], row["free_energy"]    # two arrays: K and eV/atom
```

calphy heats the system and cools it again. The two sweeps must agree, otherwise the crystal changed on the way (it
melted, for example) and the free energy means nothing. `ts_dissipation` in the table is the largest disagreement, in eV/atom.
[Temperature-scaling convergence](ts_convergence.md) finds a range where they agree.

## Parameters of pyiron

calphy's own defaults differ from those of the `Calphy` job in pyiron_atomistics. To compare with earlier pyiron
results, start from its values:

```python
from phase_diagram_workflows.free_energies.pyiron_calphy_defaults import pyiron_atomistics_calphy_parameters

parameters = pyiron_atomistics_calphy_parameters()
```

## Notebook

[Direct call and executor](../notebooks/Al_free_energy_executor_demo.ipynb)
