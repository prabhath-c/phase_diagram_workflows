"""The main functions can be imported from their subpackage, without knowing the file they are in."""

import importlib

import pytest

SUBPACKAGES = [
    "defect_energies", "free_energies", "free_energies.ts_convergence", "phase_diagram", "structures",
    "structures.point_defects", "utils",
]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_every_public_name_exists(name):
    package = importlib.import_module(f"phase_diagram_workflows.{name}")
    assert package.__all__ and len(set(package.__all__)) == len(package.__all__)
    assert [public for public in package.__all__ if not hasattr(package, public)] == []


def test_the_long_imports_still_give_the_same_objects():
    from phase_diagram_workflows.free_energies import calc_free_energy_with_calphy
    from phase_diagram_workflows.free_energies.ti_calculator import calc_free_energy_with_calphy as long_import

    assert calc_free_energy_with_calphy is long_import
