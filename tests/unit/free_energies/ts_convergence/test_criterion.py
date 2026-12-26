"""Unit tests for the criterion a bracket is judged by (calphy's ts_dissipation) and for the migration of old logs."""

import numpy as np
import pandas as pd
import pytest

import phase_diagram_workflows.free_energies.ts_convergence.single as single_module
from phase_diagram_workflows.free_energies.ts_convergence.base import bracket_criterion


class TestBracketCriterion:
    def test_the_dissipation_of_a_finished_sweep_is_the_criterion(self):
        assert bracket_criterion(pd.Series({"status": True, "ts_dissipation": 2.7e-3})) == 2.7e-3
        assert bracket_criterion({"ts_dissipation": 0.0}) == 0.0

    @pytest.mark.parametrize("row", [
        pd.Series({"status": True}),                            # a report without it (older calphy)
        pd.Series({"ts_dissipation": np.nan}),                  # sweep still running
        pd.Series({"ts_dissipation": None}),
        None,
    ])
    def test_no_dissipation_means_no_criterion(self, row):
        assert bracket_criterion(row) is None


class TestLogMigration:
    @staticmethod
    def old_log(root, rows):
        root.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["t_low", "t_high", "criterion"]).to_csv(root / "bracket_log.csv", index=False)

    @staticmethod
    def reports(monkeypatch, by_directory):
        def read(directory):
            for key, value in by_directory.items():
                if key in directory:
                    return value
            return None
        monkeypatch.setattr(single_module, "_read_criterion", read)

    def test_a_log_with_closure_criteria_gets_the_dissipation_and_keeps_the_closure(self, tmp_path, monkeypatch):
        root = tmp_path / "structure"
        self.old_log(root, [(300.0, 1000.0, 0.0019), (300.0, 950.0, np.nan)])
        self.reports(monkeypatch, {"T_300.00_1000.00": 0.0027})

        tried, criteria = single_module.load_bracket_history(str(root))
        assert tried == [(300.0, 1000.0), (300.0, 950.0)]
        assert criteria == {(300.0, 1000.0): 0.0027}                       # the pending bracket stays pending
        log = pd.read_csv(root / "bracket_log.csv")
        assert list(log["criterion_kind"]) == ["ts_dissipation"] * 2
        assert log.loc[0, "closure"] == 0.0019

    def test_a_migrated_log_is_not_migrated_again(self, tmp_path, monkeypatch):
        root = tmp_path / "structure"
        self.old_log(root, [(300.0, 1000.0, 0.0019)])
        self.reports(monkeypatch, {"T_300.00_1000.00": 0.0027})
        single_module.load_bracket_history(str(root))
        self.reports(monkeypatch, {})                                       # would raise if the report were read again
        assert single_module.load_bracket_history(str(root))[1] == {(300.0, 1000.0): 0.0027}

    def test_a_finished_bracket_without_a_dissipation_in_its_report_is_an_error_not_an_unknown(self, tmp_path, monkeypatch):
        root = tmp_path / "structure"
        self.old_log(root, [(300.0, 1000.0, 0.0019)])
        self.reports(monkeypatch, {})
        with pytest.raises(ValueError, match="no ts_dissipation"):
            single_module.load_bracket_history(str(root))

    def test_new_rows_are_written_as_dissipation(self, tmp_path):
        root = str(tmp_path / "structure")
        single_module._record_bracket(root, (300.0, 1000.0))
        single_module._record_bracket(root, (300.0, 1000.0), 0.004)
        single_module._record_bracket(root, (300.0, 950.0))
        log = pd.read_csv(tmp_path / "structure" / "bracket_log.csv")
        assert list(log["criterion_kind"]) == ["ts_dissipation", "ts_dissipation"]
        assert single_module.load_bracket_history(root)[1] == {(300.0, 1000.0): 0.004}
