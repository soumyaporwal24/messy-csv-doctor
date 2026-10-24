"""Data models and schemas for messy-csv-doctor.

This module defines the core data contracts, enumeration types, and
Pydantic models representing profiling reports, detected data quality issues,
remediation fix results, and benchmark metrics.
"""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class IssueType(str, Enum):
    """Enumeration of recognizable data quality issue types."""

    DUPLICATE_ROWS = "DUPLICATE_ROWS"
    MISSING_VALUES = "MISSING_VALUES"
    INVALID_DATES = "INVALID_DATES"
    OUTLIERS = "OUTLIERS"
    INCONSISTENT_CATEGORIES = "INCONSISTENT_CATEGORIES"
    UNIT_MISMATCH = "UNIT_MISMATCH"
    INVALID_FORMAT = "INVALID_FORMAT"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    WHITESPACE_ISSUES = "WHITESPACE_ISSUES"

    @classmethod
    def _missing_(cls, value: object) -> IssueType | None:
        """Allow case-insensitive resolution of enum members."""
        if isinstance(value, str):
            normalized = value.strip().upper()
            for member in cls:
                if member.value == normalized or member.name == normalized:
                    return member
        return None


class Severity(str, Enum):
    """Enumeration of data quality issue severity levels."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @classmethod
    def _missing_(cls, value: object) -> Severity | None:
        """Allow case-insensitive resolution of enum members."""
        if isinstance(value, str):
            normalized = value.strip().upper()
            for member in cls:
                if member.value == normalized or member.name == normalized:
                    return member
        return None


class Issue(BaseModel):
    """Represents a discrete data quality defect detected in a dataset.

    Attributes:
        issue_id: Unique string identifier for the issue (defaults to UUID4).
        issue_type: Category of data issue.
        severity: Severity level (LOW, MEDIUM, HIGH, CRITICAL).
        column: Name of the affected column, or None for whole-dataset issues.
        row_indices: Zero-based indices of the rows affected by the issue.
        description: Human-readable explanation of the detected problem.
        current_values: Sample of problematic or current offending values.
        suggested_fix: Description of the proposed remedial action.
        fix_function: Optional name of the programmatic fixer function.
        metadata: Arbitrary metadata dictionary for additional context.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    issue_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for the detected issue.",
    )
    issue_type: IssueType = Field(
        ...,
        description="Category classification of the data issue.",
    )
    severity: Severity = Field(
        ...,
        description="Severity classification of the issue.",
    )
    column: str | None = Field(
        default=None,
        description="Target column name, or None if row/table-level issue.",
    )
    row_indices: list[int] = Field(
        default_factory=list,
        description="List of row indices affected by the issue.",
    )
    description: str = Field(
        ...,
        description="Detailed description of the issue.",
    )
    current_values: list[Any] = Field(
        default_factory=list,
        description="Sample or list of current offending values.",
    )
    suggested_fix: str = Field(
        default="",
        description="Explanation of the proposed remediation strategy.",
    )
    fix_function: str | None = Field(
        default=None,
        description="Name of the registered fix handler or callable.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata dictionary with additional diagnostic context.",
    )


class FixResult(BaseModel):
    """Represents the outcome of an applied data remediation action.

    Attributes:
        issue_id: Identifier of the issue addressed.
        applied: Whether the fix was successfully executed.
        rows_affected: Number of rows modified, transformed, or removed.
        description: Description of the transformation performed.
        before_snapshot: Summary or sample of data values prior to fixing.
        after_snapshot: Summary or sample of data values following the fix.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    issue_id: str = Field(
        ...,
        description="Identifier of the issue that was addressed.",
    )
    applied: bool = Field(
        ...,
        description="True if the fix was successfully applied, False otherwise.",
    )
    rows_affected: int = Field(
        default=0,
        description="Number of rows altered or repaired by this fix.",
    )
    description: str = Field(
        ...,
        description="Summary of the action taken.",
    )
    before_snapshot: dict[str, Any] = Field(
        default_factory=dict,
        description="State representation of the data before modification.",
    )
    after_snapshot: dict[str, Any] = Field(
        default_factory=dict,
        description="State representation of the data after modification.",
    )


class ColumnProfile(BaseModel):
    """Profiling metrics and statistical summary for a single column.

    Attributes:
        name: Name of the column.
        dtype: Native pandas data type as a string.
        null_count: Number of missing / null values.
        null_pct: Percentage of null values (0.0 to 100.0).
        unique_count: Number of distinct values.
        unique_pct: Percentage of distinct values (0.0 to 100.0).
        sample_values: Representative non-null sample values.
        stats: Statistical metrics (e.g. min, max, mean, std, quantiles).
        inferred_type: Inferred semantic data type (e.g., 'date', 'email', 'currency').
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    name: str = Field(
        ...,
        description="Name of the column.",
    )
    dtype: str = Field(
        ...,
        description="String representation of the column data type.",
    )
    null_count: int = Field(
        default=0,
        description="Total count of null or empty values.",
    )
    null_pct: float = Field(
        default=0.0,
        description="Percentage of missing values.",
    )
    unique_count: int = Field(
        default=0,
        description="Count of distinct values.",
    )
    unique_pct: float = Field(
        default=0.0,
        description="Percentage of distinct values.",
    )
    sample_values: list[Any] = Field(
        default_factory=list,
        description="Sample representative values from the column.",
    )
    stats: dict[str, Any] = Field(
        default_factory=dict,
        description="Descriptive statistics dictionary.",
    )
    inferred_type: str | None = Field(
        default=None,
        description="Inferred semantic or domain type if identified.",
    )


class ProfileReport(BaseModel):
    """Comprehensive dataset-level profile report.

    Attributes:
        row_count: Total number of rows in the dataset.
        column_count: Total number of columns in the dataset.
        columns: Mapping of column names to ColumnProfile instances.
        duplicate_count: Number of completely duplicate rows.
        memory_usage_mb: Approximate memory footprint in megabytes.
        issues_found: Count of detected data quality anomalies.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    row_count: int = Field(
        ...,
        description="Total row count.",
    )
    column_count: int = Field(
        ...,
        description="Total column count.",
    )
    columns: dict[str, ColumnProfile] = Field(
        default_factory=dict,
        description="Profiles for each individual column.",
    )
    duplicate_count: int = Field(
        default=0,
        description="Number of duplicate rows in the dataset.",
    )
    memory_usage_mb: float = Field(
        default=0.0,
        description="Memory usage of the dataset in megabytes.",
    )
    issues_found: int = Field(
        default=0,
        description="Total count of detected issues across the dataset.",
    )


class BenchmarkResult(BaseModel):
    """Benchmarking metrics evaluating issue detection and remediation.

    Attributes:
        dataset_name: Name or path identifier of the benchmark dataset.
        total_injected: Number of synthetic or known issues injected.
        detected: Number of injected issues correctly detected.
        correctly_fixed: Number of injected issues successfully healed.
        false_positives: Number of non-issues flagged as defects.
        detection_rate: Proportion of injected issues detected (0.0 to 1.0).
        fix_rate: Proportion of injected issues correctly fixed (0.0 to 1.0).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    dataset_name: str = Field(
        ...,
        description="Identifier of the benchmark dataset.",
    )
    total_injected: int = Field(
        default=0,
        description="Total number of known/injected issues in the dataset.",
    )
    detected: int = Field(
        default=0,
        description="Number of injected defects correctly identified.",
    )
    correctly_fixed: int = Field(
        default=0,
        description="Number of injected defects successfully corrected.",
    )
    false_positives: int = Field(
        default=0,
        description="Count of false-positive detections.",
    )
    detection_rate: float = Field(
        default=0.0,
        description="Proportion of injected defects detected (0.0 to 1.0).",
    )
    fix_rate: float = Field(
        default=0.0,
        description="Proportion of injected defects correctly fixed (0.0 to 1.0).",
    )

    @model_validator(mode="before")
    @classmethod
    def calculate_default_rates(cls, data: Any) -> Any:
        """Compute detection_rate and fix_rate if not explicitly provided."""
        if isinstance(data, dict):
            total = data.get("total_injected", 0)
            if total > 0:
                detected = data.get("detected", 0)
                fixed = data.get("correctly_fixed", 0)
                if data.get("detection_rate") is None:
                    data["detection_rate"] = round(detected / total, 4)
                if data.get("fix_rate") is None:
                    data["fix_rate"] = round(fixed / total, 4)
        return data


class AuditEntry(BaseModel):
    """Detailed record of an individual remediation action or skip."""

    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    timestamp: str = Field(description="ISO 8601 timestamp of when action occurred.")
    issue_id: str = Field(description="Identifier of related Issue.")
    issue_type: IssueType | str = Field(description="Issue category classification.")
    action: str = Field(description="Remediation status: 'FIXED' or 'SKIPPED'.")
    column: str | None = Field(default=None, description="Affected column or None.")
    rows_affected: int = Field(default=0, description="Count of modified rows.")
    description: str = Field(default="", description="Summary of action taken.")
    before_values: list[Any] = Field(default_factory=list, description="Sample of offending values before fix.")
    after_values: list[Any] = Field(default_factory=list, description="Sample of repaired values after fix.")
    reason: str = Field(default="", description="Explanation or justification.")


class ValidationReport(BaseModel):
    """Validation report evaluating cleaning outcomes and data integrity."""

    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    passed: bool = Field(description="Whether all critical validation checks passed.")
    checks: list[dict[str, Any]] = Field(default_factory=list, description="Detailed individual validation check results.")
    warnings: list[str] = Field(default_factory=list, description="List of non-critical warnings or flags.")


__all__ = [
    "AuditEntry",
    "BenchmarkResult",
    "ColumnProfile",
    "FixResult",
    "Issue",
    "IssueType",
    "ProfileReport",
    "Severity",
    "ValidationReport",
]

