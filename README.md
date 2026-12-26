# Phase Diagram Workflows

🔬 **Advanced workflows for phase diagram calculations using Calphy and LAMMPS**

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-BSD%203--Clause-blue)](LICENSE)
[![Calphy](https://img.shields.io/badge/built_with-calphy-orange)](https://github.com/ICAMS/calphy)

[![Documentation](https://readthedocs.org/projects/phase-diagram-workflows/badge/?version=latest)](https://phase-diagram-workflows.readthedocs.io)
[![Tests](https://github.com/prabhath-c/phase_diagram_workflows/actions/workflows/tests.yml/badge.svg)](https://github.com/prabhath-c/phase_diagram_workflows/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/prabhath-c/phase_diagram_workflows/graph/badge.svg?token=W47QH377QH)](https://codecov.io/gh/prabhath-c/phase_diagram_workflows)

## 📋 **Overview**

**Phase Diagram Workflows** is a powerful Python package for computational materials science that provides robust workflows for calculating free energies and phase diagrams using [Calphy](https://github.com/ICAMS/calphy) and LAMMPS.

The package offers both traditional serial execution and advanced parallel execution via executorlib, making it suitable for both small-scale testing and large-scale HPC calculations.

## 🚀 **Features**

### **Core Functionality**
- ✅ **Free Energy Calculations**: Thermodynamic-integration (TI) free energies with Calphy (`fe`, `ts` and `composition_scaling` modes), with automatic convergence of the temperature-scaling bracket (`free_energies`)
- 🧬 **Point-Defect Structures**: Vacancies, substitutions and interstitials, interstitial site discovery and symmetry-unique sublattices (`structures.point_defects`)
- ⚛️ **Defect Energies**: Relaxation, supercell-size convergence and formation energies of point defects (`defect_energies`)
- 📈 **Phase Diagrams**: Composition-energy convex hulls with DFT overlay, point-defect diagrams, and temperature-composition phase diagrams with point defects through [landau](https://github.com/eisenforschung/landau) (`phase_diagram`)
- 🌐 **Materials Project Integration**: Structure queries against the Materials Project database (`structures.materials_project`)
- 🚀 **Executor Support**: The same calls run in the notebook, on one node or as SLURM jobs, via executorlib

## 📦 **Installation**

Python 3.12 or newer is required. LAMMPS (`lammps`) and the library of interatomic potentials (`iprpy-data`) are best installed with conda, so start from the conda environment of this repository:

```bash
git clone https://github.com/prabhath-c/phase_diagram_workflows.git
cd phase_diagram_workflows
conda env create -n phase_diagrams -f .ci_support/environment.yml
conda activate phase_diagrams
pip install -e ".[executor,atomistics,materials_project,plotting,point_defects]"
```

The names in brackets are the optional extras listed below; leave out what you do not need.

## 📖 **Documentation**

[phase-diagram-workflows.readthedocs.io](https://phase-diagram-workflows.readthedocs.io): installation, a first calculation, a guide for each workflow, the example notebooks and the API reference.

To build it yourself: `pip install -r docs/requirements.txt`, then `sphinx-build -W docs docs/_build/html`, and open `docs/_build/html/index.html`.

## 🛠️ **Dependencies**

### **Core Dependencies**
- `ase` - Atomic Simulation Environment
- `calphy` - Calphy free energy calculation library
- `pandas` - Data analysis and manipulation
- `lammpsparser` - LAMMPS structure and output parsing utilities
- `ruamel.yaml` - YAML configuration support
- `pydantic` - Data validation and settings management
- `scipy` - Interstitial site discovery and convex hulls
- `landau` - Phase diagrams from free energies

### **Optional Dependencies**
- `executorlib`, `pylammpsmpi` - Parallel execution, and LAMMPS as a library (`executor` extra)
- `atomistics[lammps]` - LAMMPS-based calculators (`atomistics` extra)
- `mp-api`, `pymatgen` - Materials Project queries (`materials_project` extra)
- `plotly`, `seaborn`, `matplotlib` - Plotting (`plotting` extra)
- `spglib` - Symmetry-unique sublattice discovery for point defects (`point_defects` extra)


## 📂 **Project Structure**

```
phase_diagram_workflows/
├── src/
│   └── phase_diagram_workflows/
│       ├── structures/           # Structure generation and management
│       │   ├── materials_project.py  # Materials Project structure queries
│       │   └── point_defects/        # Defect creation, site and sublattice discovery,
│       │                             # formation-energy bookkeeping
│       ├── free_energies/        # TI free-energy calculations (Calphy)
│       │   ├── ti_calculator.py      # Run a TI calculation, gather results
│       │   ├── ti_helpers.py         # Input validation, LAMMPS and calphy input
│       │   ├── pyiron_calphy_defaults.py  # The calphy parameters pyiron_atomistics uses
│       │   ├── plotting.py           # Composition-scaling plots
│       │   └── ts_convergence/       # Temperature-scaling bracket convergence
│       ├── defect_energies/      # Relaxation, size convergence, formation energies
│       ├── phase_diagram/        # Phase diagram construction
│       │   ├── convex_hull.py        # Composition-energy convex hull, DFT overlay
│       │   ├── defect_diagram.py     # Defect energies and concentrations of one phase
│       │   └── point_defect_phase_diagram.py  # Phase diagram with point defects (landau)
│       ├── workflows/            # Placeholder for multi-step pipelines (empty so far)
│       └── utils/                # Executor recipe, nested batch execution, paths
├── docs/                         # Documentation (Sphinx, built by Read the Docs)
├── notebooks/                    # Example notebooks
├── tests/                        # Unit + integration tests (mirrors src/ layout)
├── pyproject.toml                # Project configuration
└── README.md                     # This file
```

## 🔬 **Examples**

Check out the example notebooks in the `notebooks/` directory:

- **[Al_free_energy_executor_demo.ipynb](notebooks/Al_free_energy_executor_demo.ipynb)** - Demonstrates executor integration
- **[Al_composition_scaling_demo.ipynb](notebooks/Al_composition_scaling_demo.ipynb)** - Composition scaling: free-energy difference to a starting composition, with the forward/backward plot
- **[Al_point_defects_demo.ipynb](notebooks/Al_point_defects_demo.ipynb)** - Point-defect structure creation and formation energies
- **[ts_convergence/](notebooks/ts_convergence/README.md)** - Temperature-scaling bracket convergence: four notebooks, one per driver
- **[ConvexHull_MaterialsProject.ipynb](notebooks/ConvexHull_MaterialsProject.ipynb)** - Convex hull construction with Materials Project data

## 🤝 **Contributing**

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'feat: your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a pull request

## 📜 **License**

This project is licensed under the **BSD 3-Clause License** - see the [LICENSE](LICENSE) file for details.

## 📞 **Support**

For issues, questions, or feature requests:
- Open an issue on GitHub
- Contact: p.chilakalapudi@mpi-susmat.de

---

**© 2026 Phase Diagram Workflows | MPI for Sustainable Materials**
