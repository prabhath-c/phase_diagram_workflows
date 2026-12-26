"""Convex hulls, point-defect diagrams and temperature-composition phase diagrams."""

from . import convex_hull, point_defect_phase_diagram
from .convex_hull import (
    analyze_convex_hull,
    compute_convex_hull,
    compute_mixing_energy,
    fetch_structures_and_energies,
    plot_convex_hull,
    plot_convex_hull_matplotlib,
)
from .defect_diagram import (
    concentration_table,
    defect_lines,
    plot_T_vs_dmu,
    plot_concentration_vs_composition,
    plot_concentration_vs_composition_pdm,
    plot_concentration_vs_dmu,
    plot_defect_phase_diagram,
    stable_defect_table,
)
from .point_defect_phase_diagram import (
    add_point_defects,
    build_defected_phase,
    build_interpolated_phase,
    compute_phase_diagram,
    load_line_phase,
    temperature_range,
)

__all__ = [
    "add_point_defects",
    "analyze_convex_hull",
    "build_defected_phase",
    "build_interpolated_phase",
    "compute_convex_hull",
    "compute_mixing_energy",
    "compute_phase_diagram",
    "concentration_table",
    "defect_lines",
    "fetch_structures_and_energies",
    "load_line_phase",
    "plot_T_vs_dmu",
    "plot_concentration_vs_composition",
    "plot_concentration_vs_composition_pdm",
    "plot_concentration_vs_dmu",
    "plot_convex_hull",
    "plot_convex_hull_matplotlib",
    "plot_defect_phase_diagram",
    "stable_defect_table",
    "temperature_range",
]
