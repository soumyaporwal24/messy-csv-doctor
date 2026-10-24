"""Tests for messy_csv_doctor.models."""

from __future__ import annotations

import uuid

import pytest
from messy_csv_doctor.models import (
    BenchmarkResult,
    ColumnProfile,
    FixResult,
    Issue,
    IssueType,
    ProfileReport,
    Severity,
)


def test_issue_type_enumeration() -> None:
    """Test IssueType enumeration members and string representation."""
    assert IssueType.DUPLICATE_ROWS == "DUPLICATE_ROWS"
    assert IssueType.MISSING_VALUES == "MISSING_VALUES"
    assert IssueType.INVALID_DATES == "INVALID_DATES"
    assert IssueType.OUTLIERS == "OUTLIERS"
    assert IssueType.INCONSISTENT_CATEGORIES == "INCONSISTENT_CATEGORIES"
    assert IssueType.UNIT_MISMATCH == "UNIT_MISMATCH"
    assert IssueType.INVALID_FORMAT == "INVALID_FORMAT"
    assert IssueType.TYPE_MISMATCH == "TYPE_MISMATCH"
    assert IssueType.WHITESPACE_ISSUES == "WHITESPACE_ISSUES"

    # Case-insensitive resolution
    assert IssueType("duplicate_rows") == IssueType.DUPLICATE_ROWS
    assert IssueType("MISSING_VALUES") == IssueType.MISSING_VALUES


def test_severity_enumeration() -> None:
    """Test Severity enumeration members and case-insensitivity."""
    assert Severity.LOW == "LOW"
    assert Severity.MEDIUM == "MEDIUM"
    assert Severity.HIGH == "HIGH"
    assert Severity.CRITICAL == "CRITICAL"

    # Case-insensitive resolution
    assert Severity("low") == Severity.LOW
    assert Severity("critical") == Severity.CRITICAL


def test_issue_model_defaults_and_fields() -> None:
    """Test default values and field assignment in Issue."""
    issue = Issue(
        issue_type=IssueType.MISSING_VALUES,
        severity=Severity.HIGH,
        column="age",
        row_indices=[1, 4, 10],
        description="Missing age values",
        current_values=[None, None, ""],
        suggested_fix="Impute with median",
        fix_function="impute_numeric_median",
        metadata={"impute_value": 29.5},
    )

    assert isinstance(uuid.UUID(issue.issue_id), uuid.UUID)
    assert issue.issue_type == IssueType.MISSING_VALUES
    assert issue.severity == Severity.HIGH
    assert issue.column == "age"
    assert issue.row_indices == [1, 4, 10]
    assert issue.current_values == [None, None, ""]
    assert issue.suggested_fix == "Impute with median"
    assert issue.fix_function == "impute_numeric_median"
    assert issue.metadata["impute_value"] == 29.5


def test_fix_result_model() -> None:
    """Test FixResult creation and serialization."""
    result = FixResult(
        issue_id="issue-123",
        applied=True,
        rows_affected=3,
        description="Imputed missing values with median 29.5",
        before_snapshot={"missing_count": 3},
        after_snapshot={"missing_count": 0},
    )

    assert result.issue_id == "issue-123"
    assert result.applied is True
    assert result.rows_affected == 3
    assert result.before_snapshot["missing_count"] == 3
    assert result.after_snapshot["missing_count"] == 0


def test_column_profile_model() -> None:
    """Test ColumnProfile metrics and statistics."""
    col = ColumnProfile(
        name="salary",
        dtype="float64",
        null_count=2,
        null_pct=2.0,
        unique_count=95,
        unique_pct=95.0,
        sample_values=[50000.0, 75000.0, 110000.0],
        stats={"min": 35000.0, "max": 250000.0, "mean": 82000.0},
        inferred_type="currency",
    )

    assert col.name == "salary"
    assert col.dtype == "float64"
    assert col.null_count == 2
    assert col.unique_count == 95
    assert len(col.sample_values) == 3
    assert col.inferred_type == "currency"


def test_profile_report_model() -> None:
    """Test ProfileReport composition."""
    col = ColumnProfile(
        name="id",
        dtype="int64",
        null_count=0,
        null_pct=0.0,
        unique_count=100,
        unique_pct=100.0,
        sample_values=[1, 2, 3],
    )
    report = ProfileReport(
        row_count=100,
        column_count=1,
        columns={"id": col},
        duplicate_count=0,
        memory_usage_mb=0.05,
        issues_found=0,
    )

    assert report.row_count == 100
    assert report.column_count == 1
    assert "id" in report.columns
    assert report.memory_usage_mb == 0.05


def test_benchmark_result_model_rates_calculation() -> None:
    """Test BenchmarkResult automatic rate calculations."""
    # When rates are omitted, validator computes them
    bench = BenchmarkResult(
        dataset_name="dirty_customers.csv",
        total_injected=10,
        detected=8,
        correctly_fixed=6,
        false_positives=1,
    )

    assert bench.detection_rate == 0.8
    assert bench.fix_rate == 0.6
    assert bench.false_positives == 1

    # When rates are explicitly supplied
    bench_explicit = BenchmarkResult(
        dataset_name="dirty_sales.csv",
        total_injected=20,
        detected=19,
        correctly_fixed=18,
        false_positives=0,
        detection_rate=0.95,
        fix_rate=0.90,
    )

    assert bench_explicit.detection_rate == 0.95
    assert bench_explicit.fix_rate == 0.90
