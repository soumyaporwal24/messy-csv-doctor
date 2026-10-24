"""Pandera-based schema validation engine for messy-csv-doctor.

Provides automated schema inference, deep contract validation, failure case mapping
to remediation issues, and comparative validation of cleaned vs raw datasets.
"""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pandas as pd
import pandera as pa
from pandera.errors import SchemaError, SchemaErrors

from .models import FixResult, Issue, IssueType, Severity, ValidationReport


class SchemaValidator:
    """Validates DataFrames against declarative schemas and assesses post-cleaning fidelity."""

    def infer_schema(self, df: pd.DataFrame) -> pa.DataFrameSchema:
        """Infers a Pandera DataFrameSchema from a pandas DataFrame.

        Args:
            df: The DataFrame to inspect.

        Returns:
            An inferred Pandera DataFrameSchema representing column types and nullability.
        """
        if df.empty:
            return pa.DataFrameSchema()

        try:
            return pa.infer_schema(df)
        except Exception:
            # Fallback manual column-wise inference if pa.infer_schema encounters edge cases
            columns: dict[str, pa.Column] = {}
            for col in df.columns:
                series = df[col]
                has_nulls = bool(series.isna().any())
                columns[str(col)] = pa.Column(
                    dtype=series.dtype,
                    nullable=has_nulls,
                    required=True,
                )
            return pa.DataFrameSchema(columns=columns)

    def validate(
        self, df: pd.DataFrame, schema: pa.DataFrameSchema
    ) -> list[Issue]:
        """Validates a DataFrame against a Pandera schema and converts errors into Issue objects.

        Args:
            df: The pandas DataFrame to validate.
            schema: The target Pandera DataFrameSchema.

        Returns:
            A list of Issue models corresponding to schema check violations.
        """
        issues: list[Issue] = []

        try:
            schema.validate(df, lazy=True)
            return issues
        except SchemaErrors as exc:
            failure_cases = exc.failure_cases
            if failure_cases is None or failure_cases.empty:
                return issues

            # Group failure cases by column
            grouped = failure_cases.groupby("column", dropna=False)
            for col_name, group in grouped:
                target_col = str(col_name) if pd.notna(col_name) else None
                check_names = group["check"].unique().tolist()
                failure_vals = group["failure_case"].head(10).tolist()
                clean_sample = [
                    str(v) for v in failure_vals if pd.notna(v)
                ]

                # Extract affected row indices if available
                indices: list[int] = []
                if "index" in group.columns:
                    valid_idx = group["index"].dropna()
                    indices = [int(i) for i in valid_idx if isinstance(i, (int, np.integer)) or str(i).isdigit()]

                # Determine issue type and severity
                check_str = " ".join(str(c) for c in check_names).lower()
                if "dtype" in check_str or "type" in check_str:
                    issue_type = IssueType.TYPE_MISMATCH
                    severity = Severity.HIGH
                    desc = f"Schema type mismatch in column '{target_col}': {check_names}."
                    suggested = "Coerce column to declared schema dtype."
                    fix_fn = "_fix_type_mismatches"
                elif "not_nullable" in check_str or "null" in check_str:
                    issue_type = IssueType.MISSING_VALUES
                    severity = Severity.HIGH
                    desc = f"Schema non-nullable constraint violated in '{target_col}' ({len(group)} instances)."
                    suggested = "Impute null values or adjust schema to allow nullability."
                    fix_fn = "_fix_missing_values"
                else:
                    issue_type = IssueType.INVALID_FORMAT
                    severity = Severity.MEDIUM
                    desc = f"Schema contract violation in '{target_col or 'table'}': {check_names}."
                    suggested = "Remediate format to satisfy schema checks."
                    fix_fn = "_fix_whitespace"

                issue = Issue(
                    issue_id=f"schema_{target_col or 'tbl'}_{uuid.uuid4().hex[:6]}",
                    issue_type=issue_type,
                    severity=severity,
                    column=target_col,
                    row_indices=indices,
                    description=desc,
                    current_values=clean_sample[:10],
                    suggested_fix=suggested,
                    fix_function=fix_fn,
                    metadata={"failed_checks": [str(c) for c in check_names]},
                )
                issues.append(issue)

        except SchemaError as exc:
            # Single schema failure
            col_target = exc.schema.name if exc.schema else None
            issue = Issue(
                issue_id=f"schema_err_{uuid.uuid4().hex[:6]}",
                issue_type=IssueType.INVALID_FORMAT,
                severity=Severity.HIGH,
                column=str(col_target) if col_target else None,
                row_indices=[],
                description=str(exc),
                current_values=[str(exc.check)] if exc.check else [],
                suggested_fix="Align dataset with required schema specification.",
                fix_function="_fix_whitespace",
                metadata={"error": str(exc)},
            )
            issues.append(issue)

        return issues

    def validate_cleaned(
        self,
        original_df: pd.DataFrame,
        cleaned_df: pd.DataFrame,
        issues_fixed: list[FixResult] | None = None,
    ) -> ValidationReport:
        """Validates that cleaning transformations improved dataset quality without regression.

        Args:
            original_df: Pre-cleaning raw DataFrame.
            cleaned_df: Post-cleaning remediated DataFrame.
            issues_fixed: Optional list of FixResults detailing applied operations.

        Returns:
            A ValidationReport with pass/fail evaluation, individual checks, and warnings.
        """
        checks: list[dict[str, Any]] = []
        warnings: list[str] = []
        all_passed = True

        orig_rows = len(original_df)
        clean_rows = len(cleaned_df)
        orig_cols = len(original_df.columns)
        clean_cols = len(cleaned_df.columns)

        # 1. Column Preservation Check
        missing_cols = set(original_df.columns) - set(cleaned_df.columns)
        col_preservation_passed = len(missing_cols) == 0
        checks.append(
            {
                "name": "column_preservation",
                "passed": col_preservation_passed,
                "details": (
                    "All original columns preserved."
                    if col_preservation_passed
                    else f"Missing columns in cleaned data: {list(missing_cols)}"
                ),
            }
        )
        if not col_preservation_passed:
            all_passed = False

        # 2. Row Retention Check
        # Check if row drop is justified by duplicate fixes
        dup_rows_removed = 0
        if issues_fixed:
            for fix_res in issues_fixed:
                if fix_res.applied and "duplicate" in fix_res.description.lower():
                    dup_rows_removed += fix_res.rows_affected

        expected_rows = orig_rows - dup_rows_removed
        row_diff = abs(clean_rows - expected_rows)
        row_drop_pct = (
            ((orig_rows - clean_rows) / orig_rows) * 100 if orig_rows > 0 else 0.0
        )

        row_check_passed = (row_diff == 0) or (row_drop_pct <= 20.0)
        checks.append(
            {
                "name": "row_retention",
                "passed": row_check_passed,
                "details": (
                    f"Original: {orig_rows:,} rows | Cleaned: {clean_rows:,} rows "
                    f"(Drop: {row_drop_pct:.1f}%, Expected: {expected_rows:,})"
                ),
            }
        )
        if not row_check_passed:
            all_passed = False
            warnings.append(
                f"Significant row reduction detected: dataset lost {row_drop_pct:.1f}% rows."
            )

        # 3. Null Introduction Check
        # Null count in cleaned should not unexpectedly increase
        orig_nulls = int(original_df.isna().sum().sum())
        clean_nulls = int(cleaned_df.isna().sum().sum())

        null_diff = clean_nulls - orig_nulls
        null_check_passed = null_diff <= 0

        # Account for coercions (e.g. type mismatch or invalid dates to NaN/NaT)
        coercion_fixes = False
        if issues_fixed:
            coercion_fixes = any(
                fix_res.applied
                and any(
                    k in fix_res.description.lower()
                    for k in ("coerce", "type", "date", "nan", "nat")
                )
                for fix_res in issues_fixed
            )

        if not null_check_passed and coercion_fixes:
            # Null increase was intentional due to coercing corrupted data
            null_check_passed = True
            warnings.append(
                f"Cleaned dataset has {clean_nulls:,} nulls vs {orig_nulls:,} originally, "
                "expected due to type/date coercion."
            )

        checks.append(
            {
                "name": "null_fidelity",
                "passed": null_check_passed,
                "details": (
                    f"Original nulls: {orig_nulls:,} | Cleaned nulls: {clean_nulls:,} "
                    f"(Change: {null_diff:+,})"
                ),
            }
        )
        if not null_check_passed:
            all_passed = False
            warnings.append(f"Unexpected new nulls introduced ({null_diff:+,} additional nulls).")

        # 4. Data Type Consistency Check
        dtype_changes: list[str] = []
        for col in original_df.columns:
            if col in cleaned_df.columns:
                orig_dt = original_df[col].dtype
                clean_dt = cleaned_df[col].dtype
                if orig_dt != clean_dt:
                    dtype_changes.append(f"{col}: {orig_dt} -> {clean_dt}")

        checks.append(
            {
                "name": "dtype_consistency",
                "passed": True,
                "details": (
                    f"{len(dtype_changes)} column dtype transformation(s): {dtype_changes[:3]}"
                    if dtype_changes
                    else "All column dtypes remained stable."
                ),
            }
        )

        # 5. Non-emptiness check
        not_empty = len(cleaned_df) > 0 and len(cleaned_df.columns) > 0
        checks.append(
            {
                "name": "non_empty_dataset",
                "passed": not_empty,
                "details": f"Cleaned dataset has dimension ({clean_rows}, {clean_cols}).",
            }
        )
        if not not_empty:
            all_passed = False
            warnings.append("Cleaned dataset is empty.")

        return ValidationReport(
            passed=all_passed,
            checks=checks,
            warnings=warnings,
        )
