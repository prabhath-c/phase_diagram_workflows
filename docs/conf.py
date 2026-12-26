"""Sphinx configuration. Build locally with ``sphinx-build -W docs docs/_build/html``."""

import json
import shutil
import sys
import tomllib
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT / "src"))

# Sphinx only reads files below docs/, the notebooks live next to it: copy them at every build (docs/notebooks is ignored by git)
shutil.rmtree(DOCS / "notebooks", ignore_errors=True)
shutil.copytree(ROOT / "notebooks", DOCS / "notebooks", ignore=lambda folder, names: [
    name for name in names if Path(folder, name).is_file() and not name.endswith((".ipynb", ".md"))
    or name in ("results", ".ipynb_checkpoints") or name.startswith("Aluminium_")
])


def show_plotly_figures(notebook):
    """Add HTML to the plotly figures of a copied notebook: they are stored as data only, which Sphinx cannot show."""
    content = json.loads(notebook.read_text())
    count = 0
    for cell in content["cells"]:
        for output in cell.get("outputs", []):
            figure = output.get("data", {}).get("application/vnd.plotly.v1+json")
            if figure is None:
                continue
            count += 1
            data = json.dumps(figure).replace("</", "<\\/")
            output["data"] = {"text/html": (
                f'<div id="plotly-{count}"></div><script src="https://cdn.plot.ly/plotly-3.0.1.min.js"></script>'
                f'<script>(f => Plotly.newPlot("plotly-{count}", f.data, f.layout, {{responsive: true}}))({data})</script>'
            )}
    if count:
        notebook.write_text(json.dumps(content))


for path in (DOCS / "notebooks").rglob("*.ipynb"):
    show_plotly_figures(path)

project = "Phase Diagram Workflows"
author = "Prabhath Chilakalapudi"
copyright = "2026, Prabhath Chilakalapudi"
release = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]
templates_path = ["_templates"]
exclude_patterns = ["_build"]

# notebooks are shown with the outputs stored in them, never run
nb_execution_mode = "off"
myst_enable_extensions = ["colon_fence", "dollarmath"]
myst_heading_anchors = 3

# API reference: one page per module, made from the docstrings (docs/api.md)
autosummary_generate = True
autosummary_ignore_module_all = True
autodoc_default_options = {"members": True, "member-order": "bysource", "ignore-module-all": True}
autodoc_mock_imports = [
    "atomistics", "calphy", "executorlib", "lammps", "lammpsparser", "landau", "matplotlib", "mp_api", "plotly",
    "pydantic", "pylammpsmpi", "pymatgen", "seaborn", "spglib",
]
napoleon_google_docstring = False
napoleon_use_rtype = False
default_role = "code"    # `name` in a docstring is code
python_maximum_signature_line_length = 88

html_theme = "furo"
html_title = project
html_theme_options = {
    "source_repository": "https://github.com/prabhath-c/phase_diagram_workflows/",
    "source_branch": "main",
    "source_directory": "docs/",
}
