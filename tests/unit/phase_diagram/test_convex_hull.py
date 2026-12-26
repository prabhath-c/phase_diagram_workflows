"""
Unit tests for phase_diagram_workflows.phase_diagram.convex_hull.

atomistics (real LAMMPS), executorlib (via run_nested_batch), and Materials
Project (via structures.materials_project) are all mocked at their call
boundary -- these tests never run real LAMMPS, submit a real job, or touch
the network/a real API key. The hull geometry (compute_mixing_energy,
compute_convex_hull) and the plotting functions are exercised for real:
they're cheap, deterministic, and plotly/matplotlib/seaborn are lightweight
enough to just run. See
tests/integration/phase_diagram/test_convex_hull.py for real-LAMMPS
coverage of optimize_structure/compute_energy_per_atom.
"""

from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")  # headless -- no display needed/available in CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from ase.build import bulk

from phase_diagram_workflows.phase_diagram.convex_hull import (
    _default_axis_labels,
    _default_yrange,
    _place_labels_no_overlap,
    _structure_color,
    _subscript_digits,
    analyze_convex_hull,
    compute_convex_hull,
    compute_energies_with_nested_executor,
    compute_mixing_energy,
    fetch_structures_and_energies,
    optimize_and_compute_energy_per_atom,
    optimize_structure,
    compute_energy_per_atom,
    plot_convex_hull,
    plot_convex_hull_matplotlib,
)

# All positive except the endpoints -- the lower hull is just the (0,0)-(1,0)
# edge, so exactly Al and Mg end up on it.
HULL_DF = pd.DataFrame({
    "x": [0.0, 0.25, 0.5, 0.5, 0.75, 1.0],
    "mixing_energy": [0.0, 0.105, 0.2, 0.35, 0.375, 0.0],
    "formula_pretty": ["Al", "Al3Mg", "AlMg_a", "AlMg_b", "AlMg3", "Mg"],
})

# Has a clearly negative interior point, which is always a hull vertex --
# used for the yrange-clipping tests.
HULL_DF_WITH_DIP = pd.DataFrame({
    "x": [0.0, 0.2, 0.333, 0.6, 0.8, 1.0],
    "mixing_energy": [0.0, 0.05, -0.04, 0.02, 0.05, 0.0],
    "formula_pretty": ["Al", "S1", "MgAl2", "S2", "S3", "Mg"],
})

# HULL_DF plus a second, already-computed mixing energy (e.g. from Materials
# Project's own energy_per_atom) with a deliberately different lower hull --
# dips at x=0.25 instead of a plain Al-Mg edge -- so the DFT overlay tests can
# tell the two hulls apart.
HULL_DF_WITH_DFT = HULL_DF.assign(mixing_energy_dft=[0.0, -0.55, 0.3, 0.4, -0.05, 0.0])


class TestOptimizeAndComputeEnergyPerAtom:
    @patch("atomistics.calculators.lammps.libcalculator.optimize_positions_and_volume_with_lammpslib")
    def test_optimize_structure_forwards_args(self, mock_optimize):
        atoms = bulk("Al")
        potential_df = pd.DataFrame({"Species": [["Al"]]})
        mock_optimize.return_value = "relaxed"

        result = optimize_structure(atoms, potential_df, min_style="fire")

        assert result == "relaxed"
        kwargs = mock_optimize.call_args.kwargs
        assert kwargs["structure"] is atoms
        assert kwargs["potential_dataframe"] is potential_df
        assert kwargs["min_style"] == "fire"

    @patch("atomistics.calculators.lammps.libcalculator.calc_static_with_lammpslib")
    def test_compute_energy_per_atom_divides_by_natoms(self, mock_calc_static):
        atoms = bulk("Al", cubic=True)  # 4 atoms
        potential_df = pd.DataFrame({"Species": [["Al"]]})
        mock_calc_static.return_value = {"energy": -12.0}

        epa = compute_energy_per_atom(atoms, potential_df)

        assert epa == pytest.approx(-3.0)
        assert mock_calc_static.call_args.kwargs["output_keys"] == ("energy",)

    @patch("phase_diagram_workflows.phase_diagram.convex_hull.compute_energy_per_atom")
    @patch("phase_diagram_workflows.phase_diagram.convex_hull.optimize_structure")
    def test_chains_optimize_then_static(self, mock_optimize, mock_compute_epa):
        atoms = bulk("Al")
        potential_df = pd.DataFrame()
        mock_optimize.return_value = "relaxed_atoms"
        mock_compute_epa.return_value = -3.5

        relaxed, epa = optimize_and_compute_energy_per_atom(atoms, potential_df)

        assert relaxed == "relaxed_atoms"
        assert epa == -3.5
        mock_optimize.assert_called_once_with(atoms, potential_df)
        mock_compute_epa.assert_called_once_with("relaxed_atoms", potential_df)


class TestComputeEnergiesWithNestedExecutor:
    @patch("phase_diagram_workflows.phase_diagram.convex_hull.run_nested_batch")
    def test_attaches_results_to_dataframe(self, mock_run_nested_batch):
        atoms_al, atoms_mg = bulk("Al"), bulk("Mg")
        df = pd.DataFrame({"structure_ase": [atoms_al, atoms_mg], "x": [0.0, 1.0]})
        potential_df = pd.DataFrame({"Species": [["Al", "Mg"]]})
        mock_run_nested_batch.return_value = [("relaxed_al", -3.5), ("relaxed_mg", -1.5)]

        result = compute_energies_with_nested_executor(
            df=df, atoms_col="structure_ase", potential_df=potential_df, outer_executor_cls=object,
        )

        assert list(result["atoms_relaxed"]) == ["relaxed_al", "relaxed_mg"]
        assert list(result["energy_per_atom_calc"]) == [-3.5, -1.5]
        kwargs = mock_run_nested_batch.call_args.kwargs
        assert len(kwargs["items"]) == 2
        assert kwargs["items"][0] is atoms_al
        assert kwargs["items"][1] is atoms_mg
        assert kwargs["outer_executor_cls"] is object
        assert kwargs["task_args"][0] is potential_df

    @patch("phase_diagram_workflows.phase_diagram.convex_hull.run_nested_batch")
    def test_custom_result_column_names(self, mock_run_nested_batch):
        df = pd.DataFrame({"structure_ase": [bulk("Al")]})
        mock_run_nested_batch.return_value = [("relaxed", -3.5)]

        result = compute_energies_with_nested_executor(
            df=df, atoms_col="structure_ase", potential_df=pd.DataFrame(), outer_executor_cls=object,
            result_atoms_col="my_atoms", result_value_col="my_energy",
        )

        assert "my_atoms" in result.columns
        assert "my_energy" in result.columns

    @patch("phase_diagram_workflows.phase_diagram.convex_hull.run_nested_batch")
    def test_wait_false_returns_raw_results(self, mock_run_nested_batch):
        df = pd.DataFrame({"structure_ase": [bulk("Al")]})
        mock_run_nested_batch.return_value = "a-future"

        result = compute_energies_with_nested_executor(
            df=df, atoms_col="structure_ase", potential_df=pd.DataFrame(), outer_executor_cls=object,
            wait=False,
        )

        assert result == "a-future"

    @patch("phase_diagram_workflows.phase_diagram.convex_hull.run_nested_batch")
    def test_does_not_mutate_input_dataframe(self, mock_run_nested_batch):
        df = pd.DataFrame({"structure_ase": [bulk("Al")]})
        mock_run_nested_batch.return_value = [("relaxed", -3.5)]

        compute_energies_with_nested_executor(
            df=df, atoms_col="structure_ase", potential_df=pd.DataFrame(), outer_executor_cls=object,
        )

        assert "energy_per_atom_calc" not in df.columns


class TestComputeMixingEnergy:
    def test_basic_formula(self):
        df = pd.DataFrame({"x": [0.0, 0.5, 1.0], "energy_per_atom": [-3.0, -2.0, -1.0]})
        out = compute_mixing_energy(df)
        assert out["mixing_energy"].tolist() == pytest.approx([0.0, 0.0, 0.0])

    def test_uses_minimum_energy_at_each_endpoint(self):
        df = pd.DataFrame({
            "x": [0.0, 0.0, 1.0, 1.0],
            "energy_per_atom": [-3.0, -3.5, -1.0, -0.5],
        })
        out = compute_mixing_energy(df)
        assert out.loc[out["x"] == 0.0, "mixing_energy"].tolist() == pytest.approx([0.5, 0.0])
        assert out.loc[out["x"] == 1.0, "mixing_energy"].tolist() == pytest.approx([0.0, 0.5])

    def test_raises_without_x_equal_zero(self):
        df = pd.DataFrame({"x": [0.5, 1.0], "energy_per_atom": [-2.0, -1.0]})
        with pytest.raises(ValueError, match="x == 0"):
            compute_mixing_energy(df)

    def test_raises_without_x_equal_one(self):
        df = pd.DataFrame({"x": [0.0, 0.5], "energy_per_atom": [-3.0, -2.0]})
        with pytest.raises(ValueError, match="x == 1"):
            compute_mixing_energy(df)

    def test_custom_column_names(self):
        df = pd.DataFrame({"c": [0.0, 1.0], "epa": [-3.0, -1.0]})
        out = compute_mixing_energy(df, x_col="c", energy_col="epa", mixing_energy_col="e_mix")
        assert "e_mix" in out.columns


class TestComputeConvexHull:
    def test_v_shape_returns_lower_hull_only(self):
        df = pd.DataFrame({
            "x": [0.0, 0.25, 0.5, 0.5, 0.75, 1.0],
            "y": [0.0, -0.05, -0.1, 0.2, -0.03, 0.0],
        })
        hull = compute_convex_hull(df, x_col="x", energy_col="y")
        assert hull["x"].tolist() == pytest.approx([0.0, 0.5, 1.0])
        assert hull["y"].tolist() == pytest.approx([0.0, -0.1, 0.0])

    def test_sorted_by_x(self):
        df = pd.DataFrame({"x": [1.0, 0.0, 0.5], "y": [0.0, 0.0, -0.1]})
        hull = compute_convex_hull(df, x_col="x", energy_col="y")
        assert hull["x"].is_monotonic_increasing

    def test_raises_with_fewer_than_three_points(self):
        df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 0.0]})
        with pytest.raises(ValueError, match="at least 3"):
            compute_convex_hull(df, x_col="x", energy_col="y")

    def test_drops_nan_rows_before_counting(self):
        df = pd.DataFrame({"x": [0.0, 0.5, 1.0, 0.7], "y": [0.0, -0.1, 0.0, np.nan]})
        hull = compute_convex_hull(df, x_col="x", energy_col="y")
        assert len(hull) == 3


class TestDefaultYrange:
    def test_none_when_cap_is_none(self):
        df_hull = pd.DataFrame({"e": [0.0, -0.1, 0.0]})
        assert _default_yrange(df_hull, "e", None) is None

    def test_pads_below_and_caps_above_at_hull_max_plus_margin(self):
        df_hull = pd.DataFrame({"e": [0.0, -0.1, 0.0]})
        lo, hi = _default_yrange(df_hull, "e", max_energy_above_hull=0.2)
        assert lo == pytest.approx(-0.11)  # hull_lo - 10% of hull span
        assert hi == pytest.approx(0.2)  # hull_hi (0.0) + margin


class TestDefaultAxisLabels:
    def test_matplotlib_latex_with_element(self):
        xlabel, ylabel = _default_axis_labels("x", "mixing_energy", element="Mg", latex=True)
        assert xlabel == r"$x_\mathrm{Mg}$"
        assert ylabel == "Mixing energy [eV/atom]"

    def test_plotly_html_with_element(self):
        xlabel, _ = _default_axis_labels("x", "mixing_energy", element="Mg", latex=False)
        assert xlabel == "x<sub>Mg</sub>"

    def test_generic_without_element(self):
        xlabel_latex, _ = _default_axis_labels("x", "energy_per_atom_calc", latex=True)
        xlabel_html, _ = _default_axis_labels("x", "energy_per_atom_calc", latex=False)
        assert xlabel_latex == "Composition, $x$"
        assert xlabel_html == "Composition, x"

    def test_ylabel_falls_back_for_non_mixing_energy_columns(self):
        _, ylabel = _default_axis_labels("x", "energy_per_atom_calc")
        assert ylabel == "Energy per atom [eV/atom]"


class TestStructureColor:
    def test_matches_seaborn_muted_slot_zero(self):
        import seaborn as sns

        assert _structure_color() == sns.color_palette("muted").as_hex()[0]

    def test_index_selects_other_palette_slots(self):
        import seaborn as sns

        assert _structure_color(1) == sns.color_palette("muted").as_hex()[1]


class TestSubscriptDigits:
    def test_subscripts_multi_digit_counts(self):
        assert _subscript_digits("Mg23Al30") == "Mg₂₃Al₃₀"

    def test_subscripts_single_digit_counts(self):
        assert _subscript_digits("MgAl2") == "MgAl₂"

    def test_no_digits_unchanged(self):
        assert _subscript_digits("MgAl") == "MgAl"


class TestPlaceLabelsNoOverlap:
    def teardown_method(self):
        plt.close("all")

    def test_empty_entries_returns_empty_list(self):
        fig, ax = plt.subplots()
        assert _place_labels_no_overlap(fig, ax, []) == []

    def test_far_apart_labels_keep_default_offset_and_no_leader_line(self):
        fig, ax = plt.subplots()
        ax.set_xlim(0, 1)
        ax.set_ylim(-1, 1)
        entries = [
            {"x": 0.1, "y": 0.0, "text": "Al", "color": "black"},
            {"x": 0.9, "y": 0.0, "text": "Mg", "color": "black"},
        ]

        annotations = _place_labels_no_overlap(fig, ax, entries)

        assert [a.get_text() for a in annotations] == ["Al", "Mg"]
        assert all(a.arrow_patch is None for a in annotations)

    def test_close_labels_use_free_space_above_and_below_with_no_leader_line(self):
        import matplotlib.text as mtext

        fig, ax = plt.subplots(figsize=(3, 3))
        ax.set_xlim(0.3, 0.5)
        ax.set_ylim(-0.05, 0.05)
        entries = [
            {"x": 0.39, "y": -0.02, "text": "Beta", "color": "black"},
            {"x": 0.40, "y": -0.021, "text": "Epsilon", "color": "black"},
        ]

        annotations = _place_labels_no_overlap(fig, ax, entries)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        text_bboxes = [mtext.Text.get_window_extent(a, renderer) for a in annotations]
        assert not text_bboxes[0].overlaps(text_bboxes[1])
        # Two labels, two free (no-leader-line) slots -- above and below --
        # so both should land in one without needing to be pushed further
        # out. This is the actual improvement over always stacking upward:
        # using the empty space on the other side first.
        assert all(a.arrow_patch is None for a in annotations)

    def test_three_mutually_overlapping_labels_need_a_leader_line(self):
        import matplotlib.text as mtext

        fig, ax = plt.subplots(figsize=(3, 3))
        ax.set_xlim(0.3, 0.5)
        ax.set_ylim(-0.05, 0.05)
        entries = [
            {"x": 0.38, "y": -0.020, "text": "Beta", "color": "black"},
            {"x": 0.39, "y": -0.021, "text": "Epsilon", "color": "black"},
            {"x": 0.40, "y": -0.019, "text": "Gamma", "color": "black"},
        ]

        annotations = _place_labels_no_overlap(fig, ax, entries)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        text_bboxes = [mtext.Text.get_window_extent(a, renderer) for a in annotations]
        for i in range(len(text_bboxes)):
            for j in range(i + 1, len(text_bboxes)):
                assert not text_bboxes[i].overlaps(text_bboxes[j])
        # Only two free slots (directly above, directly below) exist for
        # three mutually-overlapping labels, so at least one must be pushed
        # further out and picks up a leader line -- but not all three, or
        # the free slots were never used in the first place.
        needs_leader = [a.arrow_patch is not None for a in annotations]
        assert any(needs_leader)
        assert not all(needs_leader)

    def test_max_rings_exhausted_falls_back_to_last_candidate(self):
        # With max_rings=1 there are only two candidates per label (one
        # ring's above/below pair). Three labels at the exact same point
        # force the third to run through both candidates, find both
        # occupied, and exit the search loop by exhaustion rather than by
        # `break` -- the fallback path that keeps whatever the last
        # candidate offset/annotation was.
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.set_xlim(0.3, 0.5)
        ax.set_ylim(-0.05, 0.05)
        entries = [
            {"x": 0.4, "y": 0.0, "text": "Beta", "color": "black"},
            {"x": 0.4, "y": 0.0, "text": "Epsilon", "color": "black"},
            {"x": 0.4, "y": 0.0, "text": "Gamma", "color": "black"},
        ]

        annotations = _place_labels_no_overlap(fig, ax, entries, max_rings=1)

        assert [a.get_text() for a in annotations] == ["Beta", "Epsilon", "Gamma"]


class TestPlotConvexHull:
    def test_returns_figure_and_hull(self):
        fig, hull = plot_convex_hull(HULL_DF, x_col="x", energy_col="mixing_energy")
        assert len(fig.data) == 2  # structures trace + hull trace
        assert sorted(hull["formula_pretty"]) == ["Al", "Mg"]

    def test_color_col_creates_one_trace_per_group_plus_hull(self):
        df = HULL_DF.assign(space_group=["A", "A", "B", "B", "A", "B"])
        fig, _ = plot_convex_hull(df, x_col="x", energy_col="mixing_energy", color_col="space_group")
        assert len(fig.data) == 3  # 2 groups + hull

    def test_warns_when_yrange_clips_a_hull_point(self):
        with pytest.warns(UserWarning, match="clips"):
            plot_convex_hull(HULL_DF_WITH_DIP, x_col="x", energy_col="mixing_energy", yrange=(-0.02, 0.1))

    def test_no_warning_when_yrange_contains_the_hull(self):
        with warnings_as_errors():
            plot_convex_hull(HULL_DF_WITH_DIP, x_col="x", energy_col="mixing_energy", yrange=(-0.1, 0.1))

    def test_hover_shows_only_the_columns_asked_for(self):
        fig, _ = plot_convex_hull(HULL_DF, x_col="x", energy_col="mixing_energy", hover_cols=["formula_pretty"])
        assert fig.data[0].hovertemplate.startswith("formula_pretty: %{customdata[0]}<br><extra>")

    def test_element_produces_html_subscript_label(self):
        fig, _ = plot_convex_hull(HULL_DF, x_col="x", energy_col="mixing_energy", element="Mg")
        assert fig.layout.xaxis.title.text == "x<sub>Mg</sub>"

    def test_explicit_labels_override_defaults(self):
        fig, _ = plot_convex_hull(HULL_DF, x_col="x", energy_col="mixing_energy", xlabel="custom x", ylabel="custom y")
        assert fig.layout.xaxis.title.text == "custom x"
        assert fig.layout.yaxis.title.text == "custom y"

    def test_dft_overlay_adds_a_third_trace(self):
        fig, _ = plot_convex_hull(
            HULL_DF_WITH_DFT, x_col="x", energy_col="mixing_energy", dft_mixing_energy_col="mixing_energy_dft",
        )
        assert len(fig.data) == 3
        assert fig.data[2].name == "Convex hull (DFT)"

    def test_no_dft_overlay_by_default(self):
        fig, _ = plot_convex_hull(HULL_DF, x_col="x", energy_col="mixing_energy")
        assert len(fig.data) == 2

    def test_yrange_auto_scales_to_outliers_by_default(self):
        # Regression test: max_energy_above_hull used to default to 0.2,
        # silently capping the y-axis even when nobody asked for a cap.
        # With no yrange/max_energy_above_hull given, a point far above the
        # hull must not be clipped out of the view -- yaxis.range should be
        # left unset (None) so plotly's own autorange handles it.
        df = HULL_DF.copy()
        df.loc[len(df)] = [0.4, 0.5, "Outlier"]
        fig, _ = plot_convex_hull(df, x_col="x", energy_col="mixing_energy")
        assert fig.layout.yaxis.range is None


class TestPlotConvexHullMatplotlib:
    def teardown_method(self):
        plt.close("all")

    def test_returns_fig_ax_hull(self):
        fig, ax, hull = plot_convex_hull_matplotlib(HULL_DF, x_col="x", energy_col="mixing_energy")
        assert ax.get_xlabel() == "Composition, $x$"
        assert sorted(hull["formula_pretty"]) == ["Al", "Mg"]

    def test_element_produces_latex_label(self):
        _, ax, _ = plot_convex_hull_matplotlib(HULL_DF, x_col="x", energy_col="mixing_energy", element="Mg")
        assert ax.get_xlabel() == r"$x_\mathrm{Mg}$"

    def test_warns_when_yrange_clips_a_hull_point(self):
        with pytest.warns(UserWarning, match="clips"):
            plot_convex_hull_matplotlib(HULL_DF_WITH_DIP, x_col="x", energy_col="mixing_energy", yrange=(-0.02, 0.1))

    def test_no_warning_when_yrange_contains_the_hull(self):
        with warnings_as_errors():
            _, ax, _ = plot_convex_hull_matplotlib(HULL_DF_WITH_DIP, x_col="x", energy_col="mixing_energy", yrange=(-0.1, 0.1))
        assert ax.get_ylim() == (-0.1, 0.1)

    def test_reuses_provided_axes(self):
        fig, ax = plt.subplots()
        fig2, ax2, _ = plot_convex_hull_matplotlib(HULL_DF, x_col="x", energy_col="mixing_energy", ax=ax)
        assert ax2 is ax
        assert fig2 is fig

    def test_no_labels_when_label_col_is_none(self):
        fig, ax, _ = plot_convex_hull_matplotlib(HULL_DF, x_col="x", energy_col="mixing_energy", label_col=None)
        assert len(ax.texts) == 0

    def test_no_legend_without_dft_overlay(self):
        _, ax, _ = plot_convex_hull_matplotlib(HULL_DF, x_col="x", energy_col="mixing_energy")
        assert ax.get_legend() is None

    def test_yrange_auto_scales_to_outliers_by_default(self):
        # Regression test: max_energy_above_hull used to default to 0.2,
        # silently capping the y-axis even when nobody asked for a cap.
        # With no yrange/max_energy_above_hull given, a point far above the
        # hull (0.5) must still be visible, not clipped out of the view.
        df = HULL_DF.copy()
        df.loc[len(df)] = [0.4, 0.5, "Outlier"]
        _, ax, _ = plot_convex_hull_matplotlib(df, x_col="x", energy_col="mixing_energy")
        assert ax.get_ylim()[1] > 0.3

    def test_dft_overlay_adds_dashed_hull_and_legend(self):
        fig, ax, hull = plot_convex_hull_matplotlib(
            HULL_DF_WITH_DFT, x_col="x", energy_col="mixing_energy", dft_mixing_energy_col="mixing_energy_dft",
        )
        # primary hull is unaffected by the overlay
        assert sorted(hull["formula_pretty"]) == ["Al", "Mg"]
        assert ax.get_legend() is not None
        assert "--" in [line.get_linestyle() for line in ax.get_lines()]

    def test_dft_overlay_hull_vertices_are_labeled_too(self):
        _, ax, _ = plot_convex_hull_matplotlib(
            HULL_DF_WITH_DFT, x_col="x", energy_col="mixing_energy", dft_mixing_energy_col="mixing_energy_dft",
        )
        texts = {t.get_text() for t in ax.texts}
        # the DFT hull's own dip vertex (x=0.25) is on its hull but not the
        # primary one, so seeing it labeled confirms the overlay's labels
        # were actually drawn, not just its line/markers. Formula digits are
        # rendered as subscripts (see TestSubscriptDigits).
        assert _subscript_digits("Al3Mg") in texts

    def test_dft_overlay_omitted_when_label_col_is_none(self):
        _, ax, _ = plot_convex_hull_matplotlib(
            HULL_DF_WITH_DFT, x_col="x", energy_col="mixing_energy",
            dft_mixing_energy_col="mixing_energy_dft", label_col=None,
        )
        assert len(ax.texts) == 0


class TestFetchStructuresAndEnergies:
    @patch("phase_diagram_workflows.phase_diagram.convex_hull.compute_energies_with_nested_executor")
    @patch("phase_diagram_workflows.structures.materials_project.append_structure")
    @patch("phase_diagram_workflows.structures.materials_project.build_structures_dataframe")
    @patch("phase_diagram_workflows.structures.materials_project.get_materials_project_df")
    def test_derives_chemsys_from_elements(self, mock_get_mp, mock_build, mock_append, mock_compute):
        mock_get_mp.return_value = pd.DataFrame({"material_id": ["mp-1"]})
        mock_build.return_value = pd.DataFrame({"structure_ase": [bulk("Al")]})
        mock_compute.return_value = "final_df"

        result = fetch_structures_and_energies(
            elements=["Al", "Mg"], api_key="dummy", potential_df=pd.DataFrame(), outer_executor_cls=object,
        )

        mock_get_mp.assert_called_once_with("Al-Mg", "dummy", include_pure=True, fields=None)
        mock_append.assert_not_called()
        assert result == "final_df"

    @patch("phase_diagram_workflows.phase_diagram.convex_hull.compute_energies_with_nested_executor")
    @patch("phase_diagram_workflows.structures.materials_project.append_structure")
    @patch("phase_diagram_workflows.structures.materials_project.build_structures_dataframe")
    @patch("phase_diagram_workflows.structures.materials_project.get_materials_project_df")
    def test_folds_in_extra_structures(self, mock_get_mp, mock_build, mock_append, mock_compute):
        base_df = pd.DataFrame({"structure_ase": [bulk("Al")]})
        appended_df = pd.DataFrame({"structure_ase": [bulk("Al"), bulk("Mg")]})
        mock_get_mp.return_value = pd.DataFrame()
        mock_build.return_value = base_df
        mock_append.return_value = appended_df
        mock_compute.return_value = appended_df
        extra_atoms = bulk("Mg")

        fetch_structures_and_energies(
            elements=["Al", "Mg"], api_key="dummy", potential_df=pd.DataFrame(), outer_executor_cls=object,
            extra_structures=[{"atoms": extra_atoms, "material_id": "external", "formula_pretty": "Mg"}],
        )

        mock_append.assert_called_once_with(
            base_df, elements=["Al", "Mg"], atoms=extra_atoms, material_id="external", formula_pretty="Mg",
        )

    @patch("phase_diagram_workflows.phase_diagram.convex_hull.compute_energies_with_nested_executor")
    @patch("phase_diagram_workflows.structures.materials_project.build_structures_dataframe")
    @patch("phase_diagram_workflows.structures.materials_project.get_materials_project_df")
    def test_forwards_potential_and_executor_kwargs(self, mock_get_mp, mock_build, mock_compute):
        mock_get_mp.return_value = pd.DataFrame()
        mock_build.return_value = pd.DataFrame({"structure_ase": [bulk("Al")]})
        mock_compute.return_value = "final_df"
        potential_df = pd.DataFrame({"Species": [["Al"]]})

        fetch_structures_and_energies(
            elements=["Al", "Mg"], api_key="dummy", potential_df=potential_df,
            outer_executor_cls="SomeExecutor", inner_max_workers=8,
        )

        kwargs = mock_compute.call_args.kwargs
        assert kwargs["potential_df"] is potential_df
        assert kwargs["outer_executor_cls"] == "SomeExecutor"
        assert kwargs["inner_max_workers"] == 8
        assert kwargs["atoms_col"] == "structure_ase"


class TestAnalyzeConvexHull:
    def teardown_method(self):
        plt.close("all")

    @staticmethod
    def _energy_df():
        return pd.DataFrame({
            "x": [0.0, 0.25, 0.5, 0.75, 1.0],
            "energy_per_atom_calc": [-3.0, -2.9, -2.7, -1.8, -1.5],
            "formula_pretty": ["Al", "S1", "S2", "S3", "Mg"],
        })

    @staticmethod
    def _energy_df_with_dft():
        return TestAnalyzeConvexHull._energy_df().assign(
            energy_per_atom=[-3.0, -2.95, -2.0, -1.9, -1.5],
        )

    def test_dft_energy_col_adds_overlay_matplotlib(self):
        fig, ax, hull = analyze_convex_hull(
            self._energy_df_with_dft(), backend="matplotlib", dft_energy_col="energy_per_atom",
        )
        assert ax.get_legend() is not None
        assert not hull.empty

    def test_dft_energy_col_adds_overlay_plotly(self):
        fig, hull = analyze_convex_hull(
            self._energy_df_with_dft(), backend="plotly", dft_energy_col="energy_per_atom",
        )
        assert len(fig.data) == 3

    def test_dft_energy_col_none_keeps_two_traces(self):
        fig, _ = analyze_convex_hull(self._energy_df(), backend="plotly")
        assert len(fig.data) == 2

    def test_dft_energy_col_does_not_mutate_input(self):
        df = self._energy_df_with_dft()
        analyze_convex_hull(df, backend="plotly", dft_energy_col="energy_per_atom")
        assert "mixing_energy_dft" not in df.columns
        assert "mixing_energy" not in df.columns

    def test_plotly_backend(self):
        fig, hull = analyze_convex_hull(self._energy_df(), backend="plotly")
        assert len(fig.data) == 2
        assert not hull.empty

    def test_matplotlib_backend(self):
        fig, ax, hull = analyze_convex_hull(self._energy_df(), backend="matplotlib")
        assert not hull.empty

    def test_does_not_mutate_input(self):
        df = self._energy_df()
        analyze_convex_hull(df, backend="plotly")
        assert "mixing_energy" not in df.columns

    def test_unknown_backend_raises(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            analyze_convex_hull(self._energy_df(), backend="bokeh")


class warnings_as_errors:
    """Context manager: fail the test if any warning is raised inside it."""

    def __enter__(self):
        import warnings

        self._catcher = warnings.catch_warnings()
        self._catcher.__enter__()
        warnings.simplefilter("error")
        return self

    def __exit__(self, *exc):
        return self._catcher.__exit__(*exc)
