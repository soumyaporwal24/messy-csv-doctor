"""Unit and functional tests for the IssueDetector engine in messy-csv-doctor.

Verifies detection accuracy across duplicate rows, null and sentinel missing values,
statistical outliers, inconsistent categorical typos, and whitespace defects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from messy_csv_doctor.detectors import IssueDetector
from messy_csv_doctor.models import IssueType, Severity


class TestIssueDetector:
    """Test suite covering the multi-category IssueDetector detection rules."""

    def test_duplicate_rows_detection(self) -> None:
        """Verifies duplicate row detector accurately flags exact row clones."""
        df = pd.DataFrame(
            {
                "id": [101, 102, 103, 104, 101, 102],
                "name": ["Alice", "Bob", "Charlie", "David", "Alice", "Bob"],
                "score": [88.5, 92.0, 79.5, 85.0, 88.5, 92.0],
            }
        )

        detector = IssueDetector()
        issues = detector.detect_all(df)

        dup_issues = [i for i in issues if i.issue_type == IssueType.DUPLICATE_ROWS]
        assert len(dup_issues) == 1

        dup_issue = dup_issues[0]
        assert dup_issue.column is None
        assert dup_issue.row_indices == [4, 5]
        assert dup_issue.metadata["duplicate_count"] == 2
        assert dup_issue.fix_function == "_fix_duplicates"

    def test_missing_values_detection(self) -> None:
        """Verifies missing value detector finds standard NaNs, None, and sentinel strings."""
        df = pd.DataFrame(
            {
                "city": [
                    "New York",
                    np.nan,
                    "Chicago",
                    "N/A",
                    "Houston",
                    "",
                    "Phoenix",
                    "null",
                    None,
                    "Dallas",
                ],
                "population": [8300000, 2700000, 2600000, 2300000, 2200000, 1600000, 1500000, 1400000, 1300000, 1200000],
            }
        )

        detector = IssueDetector()
        issues = detector.detect_all(df)

        missing_issues = [
            i for i in issues if i.issue_type == IssueType.MISSING_VALUES and i.column == "city"
        ]
        assert len(missing_issues) == 1

        issue = missing_issues[0]
        # Sentinels at rows 1 (nan), 3 ('N/A'), 5 (''), 7 ('null'), 8 (None)
        expected_indices = {1, 3, 5, 7, 8}
        assert set(issue.row_indices) == expected_indices
        assert issue.metadata["missing_count"] == 5

    def test_outlier_detection_flags_extreme_multiples(self) -> None:
        """Verifies outlier detection flags values significantly exceeding standard distributions."""
        # 14 normal values around 50, with one value 100x the mean at index 5
        values = [
            50.0, 52.0, 49.0, 51.0, 50.0, 5000.0, 48.0, 52.0,
            51.0, 50.0, 49.0, 52.0, 50.0, 51.0, 50.0,
        ]
        df = pd.DataFrame({"salary": values})

        detector = IssueDetector()
        issues = detector.detect_all(df)

        outlier_issues = [
            i for i in issues if i.issue_type == IssueType.OUTLIERS and i.column == "salary"
        ]
        assert len(outlier_issues) == 1

        issue = outlier_issues[0]
        assert 5 in issue.row_indices
        assert issue.metadata["outlier_count"] >= 1
        assert issue.metadata["upper_bound"] < 5000.0

    def test_inconsistent_category_typos_detection(self) -> None:
        """Verifies fuzzy matching catches spelling variations and typos in low-cardinality columns."""
        departments = (
            ["Engineering"] * 10
            + ["Enigneering"]  # Character swap typo
            + ["Marketing"] * 10
            + ["Markting"]  # Character deletion typo
        )
        df = pd.DataFrame({"department": departments})

        detector = IssueDetector(sensitivity="medium")
        issues = detector.detect_all(df)

        cat_issues = [
            i
            for i in issues
            if i.issue_type == IssueType.INCONSISTENT_CATEGORIES
            and i.column == "department"
        ]
        assert len(cat_issues) == 1

        issue = cat_issues[0]
        mapping = issue.metadata.get("mapping", {})
        # Typos should be remapped to canonical dominant category
        assert "Enigneering" in mapping or "Markting" in mapping
        assert 10 in issue.row_indices or 21 in issue.row_indices

    def test_whitespace_issues_detection(self) -> None:
        """Verifies whitespace detector finds leading, trailing, and excessive inner spaces."""
        df = pd.DataFrame(
            {
                "full_name": [
                    "Alice Smith",
                    "  Bob Jones",       # Leading whitespace
                    "Charlie Brown   ",  # Trailing whitespace
                    "David   Miller",    # Double internal whitespace
                    "Emma Watson",
                ]
            }
        )

        detector = IssueDetector()
        issues = detector.detect_all(df)

        ws_issues = [
            i
            for i in issues
            if i.issue_type == IssueType.WHITESPACE_ISSUES
            and i.column == "full_name"
        ]
        assert len(ws_issues) == 1

        issue = ws_issues[0]
        assert set(issue.row_indices) == {1, 2, 3}
        assert issue.metadata["whitespace_count"] == 3

    def test_invalid_dates_detection(self) -> None:
        """Verifies date detector identifies unparseable and out-of-range dates."""
        df = pd.DataFrame(
            {
                "hire_date": [
                    "2022-01-15",
                    "2023-04-20",
                    "31/13/2024",  # Invalid month
                    "not-a-date",  # Unparseable text
                    "2021-11-05",
                    "2099-99-99",  # Out of range
                ]
            }
        )

        detector = IssueDetector()
        issues = detector.detect_all(df)

        date_issues = [
            i
            for i in issues
            if i.issue_type == IssueType.INVALID_DATES and i.column == "hire_date"
        ]
        assert len(date_issues) == 1

        issue = date_issues[0]
        assert set(issue.row_indices) == {2, 3, 5}

    def test_type_mismatch_detection(self) -> None:
        """Verifies type mismatch detector identifies rogue strings in predominantly numeric columns."""
        df = pd.DataFrame(
            {
                "price": [
                    19.99,
                    24.50,
                    15.00,
                    45.20,
                    "rogue_string",  # Non-sentinel text
                    89.90,
                    12.00,
                    33.40,
                ]
            }
        )

        detector = IssueDetector()
        issues = detector.detect_all(df)

        type_issues = [
            i
            for i in issues
            if i.issue_type == IssueType.TYPE_MISMATCH and i.column == "price"
        ]
        assert len(type_issues) == 1

        issue = type_issues[0]
        assert 4 in issue.row_indices

    def test_empty_dataframe_returns_no_issues(self) -> None:
        """Verifies detector safely handles empty DataFrames without errors."""
        empty_df = pd.DataFrame()
        detector = IssueDetector()
        assert detector.detect_all(empty_df) == []

    def test_sensitivity_parameter_configuration(self) -> None:
        """Verifies sensitivity parameter adjusts detection thresholds."""
        det_high = IssueDetector(sensitivity="high")
        det_med = IssueDetector(sensitivity="medium")
        det_low = IssueDetector(sensitivity="low")

        assert det_high.iqr_multiplier < det_med.iqr_multiplier < det_low.iqr_multiplier
        assert det_high.z_threshold < det_med.z_threshold < det_low.z_threshold
        assert det_high.fuzzy_threshold < det_med.fuzzy_threshold <= det_low.fuzzy_threshold
