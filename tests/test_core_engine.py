"""Comprehensive unit tests for the core detection and profiling engine."""

from __future__ import annotations

import tempfile
import numpy as np
import pandas as pd
import pandera as pa
import pytest

from messy_csv_doctor.audit_log import AuditLog
from messy_csv_doctor.detectors import IssueDetector
from messy_csv_doctor.fixers import DataFixer
from messy_csv_doctor.models import (
    AuditEntry,
    FixResult,
    Issue,
    IssueType,
    ProfileReport,
    Severity,
    ValidationReport,
)
from messy_csv_doctor.profiler import DataProfiler
from messy_csv_doctor.validators import SchemaValidator


def create_sample_messy_dataframe() -> pd.DataFrame:
    """Creates a sample messy DataFrame with known defects."""
    data = {
        "id": [1, 2, 3, 4, 5, 5, 7, 8, 9, 10],
        "name": [
            "  Alice  ",
            "Bob",
            "Charlie   Smith",
            "David",
            "Eva",
            "Eva",  # Duplicate row candidate
            "Frank",
            "Grace",
            "Heidi",
            "Ivan",
        ],
        "email": [
            "alice@example.com",
            "bob@example.com",
            "charlie@domain.org",
            "david@test.co",
            "eva@work.io",
            "eva@work.io",
            "frank@mail.net",
            "grace@portal.org",
            "heidi@company.com",
            "ivan@university.edu",
        ],
        "age": [25, 30, 28, 999, 22, 22, np.nan, 29, 31, 35],  # 999 is outlier, NaN is missing
        "salary": ["50000", "60000", "55000", "invalid_num", "70000", "70000", "80000", "75000", "62000", "68000"],  # type mismatch
        "state": [
            "California",
            "Calfornia",  # typo
            "California",
            "New York",
            "New York",
            "New York",
            "Texas",
            "Texas",
            "Texass",  # typo
            "California",
        ],
        "join_date": [
            "2023-01-15",
            "2023-02-20",
            "not-a-date",  # invalid date
            "1850-05-12",  # pre-1900 date
            "2023-05-10",
            "2023-05-10",
            "2023-06-01",
            "2023-07-04",
            "2023-08-15",
            "2023-09-30",
        ],
        "weight": [
            "70kg",
            "72kg",
            "165lbs",  # unit mismatch
            "68kg",
            "65kg",
            "65kg",
            "80kg",
            "175lbs",  # unit mismatch
            "74kg",
            "71kg",
        ],
        "status": ["active", "active", "n/a", "pending", "active", "active", "inactive", "-", "active", "pending"],  # sentinel nulls
    }
    return pd.DataFrame(data)


class TestDataProfiler:
    """Tests for the DataProfiler class."""

    def test_profiler_computes_metrics(self):
        df = create_sample_messy_dataframe()
        profiler = DataProfiler()
        report = profiler.profile(df)

        assert report.row_count == 10
        assert report.column_count == 9
        assert report.duplicate_count == 1
        assert report.memory_usage_mb > 0

        # Check column profiles
        assert "name" in report.columns
        assert "email" in report.columns
        assert "age" in report.columns

        # Check semantic types
        assert report.columns["email"].inferred_type == "email"
        assert report.columns["age"].dtype in ("float64", "float32", "object")

    def test_summary_table_generation(self):
        df = create_sample_messy_dataframe()
        profiler = DataProfiler()
        report = profiler.profile(df)
        table = profiler.summary_table(report)
        assert table is not None
        assert table.row_count == 9


class TestIssueDetector:
    """Tests for the IssueDetector class."""

    def test_detect_all_identifies_defects(self):
        df = create_sample_messy_dataframe()
        detector = IssueDetector(sensitivity="medium")
        issues = detector.detect_all(df)

        issue_types = {issue.issue_type for issue in issues}

        assert IssueType.DUPLICATE_ROWS in issue_types
        assert IssueType.MISSING_VALUES in issue_types
        assert IssueType.INVALID_DATES in issue_types
        assert IssueType.OUTLIERS in issue_types
        assert IssueType.INCONSISTENT_CATEGORIES in issue_types
        assert IssueType.UNIT_MISMATCH in issue_types
        assert IssueType.WHITESPACE_ISSUES in issue_types
        assert IssueType.TYPE_MISMATCH in issue_types

    def test_detect_duplicates(self):
        df = create_sample_messy_dataframe()
        detector = IssueDetector()
        issues = detector._detect_duplicates(df)
        assert len(issues) == 1
        assert issues[0].issue_type == IssueType.DUPLICATE_ROWS
        assert 5 in issues[0].row_indices

    def test_detect_missing_values_and_sentinels(self):
        df = create_sample_messy_dataframe()
        detector = IssueDetector()
        issues = detector._detect_missing_values(df)

        cols_with_missing = {i.column for i in issues}
        assert "age" in cols_with_missing  # NaN
        assert "status" in cols_with_missing  # 'n/a' and '-'


class TestDataFixerAndAuditLog:
    """Tests for DataFixer and AuditLog classes."""

    def test_fix_duplicates(self):
        df = create_sample_messy_dataframe()
        audit = AuditLog(original_path="test.csv")
        fixer = DataFixer(audit=audit)
        detector = IssueDetector()

        dup_issues = detector._detect_duplicates(df)
        assert len(dup_issues) > 0

        cleaned_df, result = fixer.fix(df, dup_issues[0], approved=True)
        assert result.applied is True
        assert len(cleaned_df) == 9
        assert len(audit.entries) == 1
        assert audit.entries[0].action == "FIXED"

    def test_fix_skipped(self):
        df = create_sample_messy_dataframe()
        audit = AuditLog(original_path="test.csv")
        fixer = DataFixer(audit=audit)
        detector = IssueDetector()

        dup_issues = detector._detect_duplicates(df)
        cleaned_df, result = fixer.fix(df, dup_issues[0], approved=False)

        assert result.applied is False
        assert len(cleaned_df) == 10
        assert len(audit.entries) == 1
        assert audit.entries[0].action == "SKIPPED"

    def test_fix_inconsistent_categories(self):
        df = create_sample_messy_dataframe()
        audit = AuditLog()
        fixer = DataFixer(audit=audit)
        profile = DataProfiler().profile(df)
        detector = IssueDetector()

        cat_issues = detector._detect_inconsistent_categories(df, profile)
        assert len(cat_issues) > 0

        state_issue = next(i for i in cat_issues if i.column == "state")
        cleaned_df, result = fixer.fix(df, state_issue, approved=True)

        assert result.applied is True
        assert "Calfornia" not in cleaned_df["state"].values
        assert "California" in cleaned_df["state"].values

    def test_generate_script(self):
        df = create_sample_messy_dataframe()
        audit = AuditLog(original_path="sample.csv")
        fixer = DataFixer(audit=audit)
        detector = IssueDetector()
        profile = DataProfiler().profile(df)

        issues = detector.detect_all(df, profile)
        fixed_results: list[FixResult] = []
        current_df = df

        for issue in issues[:3]:
            current_df, res = fixer.fix(current_df, issue, approved=True)
            fixed_results.append(res)

        script = fixer.generate_script(fixed_results, original_path="sample.csv")
        assert "def clean_dataset" in script
        assert "sample.csv" in script
        assert "pd.read_csv" in script

    def test_audit_log_serialization(self):
        audit = AuditLog(original_path="test_source.csv")
        issue = Issue(
            issue_id="test_1",
            issue_type=IssueType.WHITESPACE_ISSUES,
            severity=Severity.LOW,
            column="col_a",
            description="Leading whitespace",
        )
        result = FixResult(
            issue_id="test_1",
            applied=True,
            rows_affected=5,
            description="Normalized whitespace",
        )
        audit.log_fix(issue, result)
        audit.log_skip(issue, "User decided not to apply")

        summary = audit.summary()
        assert summary["total_issues"] == 2
        assert summary["fixed"] == 1
        assert summary["skipped"] == 1

        md = audit.to_markdown()
        assert "| FIXED |" in md
        assert "| _SKIPPED_ |" in md

        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
            tmp_path = tmp.name

        audit.save(tmp_path)
        loaded = AuditLog.load(tmp_path)
        assert len(loaded.entries) == 2
        assert loaded.entries[0].action == "FIXED"


class TestSchemaValidator:
    """Tests for SchemaValidator class."""

    def test_infer_and_validate(self):
        df = pd.DataFrame({"id": [1, 2, 3], "val": [10.5, 20.2, 30.1]})
        validator = SchemaValidator()
        schema = validator.infer_schema(df)
        assert schema is not None

        # Clean validation
        issues = validator.validate(df, schema)
        assert len(issues) == 0

        # Corrupted DataFrame validation
        corrupted_df = pd.DataFrame({"id": [1, "two", 3], "val": [10.5, np.nan, 30.1]})
        issues_corrupted = validator.validate(corrupted_df, schema)
        assert len(issues_corrupted) > 0

    def test_validate_cleaned(self):
        orig_df = pd.DataFrame({"a": [1, 2, 2, 4], "b": ["x", "y", "y", "z"]})
        clean_df = pd.DataFrame({"a": [1, 2, 4], "b": ["x", "y", "z"]})
        dup_fix = FixResult(
            issue_id="dup_1",
            applied=True,
            rows_affected=1,
            description="Dropped duplicate row",
        )

        validator = SchemaValidator()
        report = validator.validate_cleaned(orig_df, clean_df, [dup_fix])
        assert isinstance(report, ValidationReport)
        assert report.passed is True
        assert len(report.checks) >= 4
