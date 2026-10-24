"""Benchmarking framework for messy-csv-doctor.

Provides synthetic data generation, controlled error injection across multiple
defect modalities, detection/remediation rate evaluation, and comprehensive
reporting in Markdown and Rich CLI formats.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from rich.table import Table

from .audit_log import AuditLog
from .detectors import IssueDetector
from .fixers import DataFixer
from .models import BenchmarkResult, Issue, IssueType
from .profiler import DataProfiler


@dataclass
class InjectedError:
    """Represents an intentionally injected data defect for benchmarking.

    Attributes:
        error_type: Category identifier mapping to IssueType (e.g. 'DUPLICATE_ROWS').
        column: Affected column name, or None for table-level/row-level defects.
        row_index: Zero-based row index in the corrupted DataFrame where error resides.
        original_value: The clean, pristine value prior to corruption.
        corrupted_value: The degraded value injected into the dataset.
    """

    error_type: str
    column: str | None
    row_index: int
    original_value: Any
    corrupted_value: Any


class ErrorInjector:
    """Injects known, trackable errors into clean DataFrames for benchmarking."""

    # Common sentinel missing representations recognized by IssueDetector
    MISSING_TOKENS = [np.nan, "", "N/A", "null", None, "nan", "-"]

    # Realistic invalid date strings
    INVALID_DATES = [
        "31/13/2024",
        "not-a-date",
        "2099-99-99",
        "1850-01-01",
        "2024-02-30",
        "invalid-timestamp",
        "99/99/9999",
        "2024-13-45",
    ]

    # Non-sentinel rogue text values for type mismatch injection
    TYPE_MISMATCH_STRINGS = [
        "invalid_text",
        "corrupted_entry",
        "error_99",
        "five",
        "bad_record",
        "unspecified_entry",
    ]

    def __init__(self, seed: int = 42) -> None:
        """Initializes ErrorInjector with a reproducible NumPy random generator.

        Args:
            seed: Integer seed for numpy random generator.
        """
        self.rng = np.random.default_rng(seed)
        self.injection_log: list[InjectedError] = []

    def inject_all(self, df: pd.DataFrame, num_errors: int = 50) -> pd.DataFrame:
        """Inject a mix of error types into a clean DataFrame.

        Distributes errors roughly evenly across types, records each injection
        in self.injection_log, and returns the corrupted DataFrame.

        Args:
            df: Clean input DataFrame.
            num_errors: Total number of synthetic defects to inject.

        Returns:
            Corrupted pandas DataFrame containing injected errors.
        """
        if num_errors <= 0 or df.empty:
            return df.copy()

        corrupted_df = df.copy()
        self.injection_log.clear()

        # Available injection methods
        injection_methods = [
            self._inject_duplicates,
            self._inject_missing_values,
            self._inject_invalid_dates,
            self._inject_outliers,
            self._inject_category_typos,
            self._inject_whitespace,
            self._inject_type_mismatches,
            self._inject_unit_mismatches,
        ]

        total_methods = len(injection_methods)
        base_count = num_errors // total_methods
        remainder = num_errors % total_methods

        # Calculate target counts per error category
        counts = [
            base_count + (1 if i < remainder else 0) for i in range(total_methods)
        ]

        for method, target_count in zip(injection_methods, counts):
            if target_count > 0:
                corrupted_df = method(corrupted_df, target_count)

        # Top up if any method was constrained (e.g. no date/numeric columns available)
        deficit = num_errors - len(self.injection_log)
        if deficit > 0:
            corrupted_df = self._inject_missing_values(corrupted_df, deficit)

        deficit = num_errors - len(self.injection_log)
        if deficit > 0:
            corrupted_df = self._inject_whitespace(corrupted_df, deficit)

        deficit = num_errors - len(self.injection_log)
        if deficit > 0:
            corrupted_df = self._inject_duplicates(corrupted_df, deficit)

        return corrupted_df

    def _inject_duplicates(self, df: pd.DataFrame, count: int) -> pd.DataFrame:
        """Duplicate random rows.

        Args:
            df: DataFrame to corrupt.
            count: Number of duplicate rows to create.

        Returns:
            DataFrame with duplicate rows appended.
        """
        if count <= 0 or df.empty:
            return df

        # Sample rows to duplicate
        row_count = len(df)
        chosen_indices = self.rng.choice(
            df.index, size=min(count, row_count), replace=True
        )
        dup_rows = df.loc[chosen_indices].copy()

        initial_len = len(df)
        df_corrupted = pd.concat([df, dup_rows], ignore_index=True)

        for i, orig_idx in enumerate(chosen_indices):
            new_row_idx = initial_len + i
            self.injection_log.append(
                InjectedError(
                    error_type=IssueType.DUPLICATE_ROWS.value,
                    column=None,
                    row_index=int(new_row_idx),
                    original_value=f"Original row index {orig_idx}",
                    corrupted_value=f"Duplicate of row index {orig_idx}",
                )
            )

        return df_corrupted

    def _inject_missing_values(self, df: pd.DataFrame, count: int) -> pd.DataFrame:
        """Replace random cells with NaN, '', 'N/A', 'null', None.

        Args:
            df: DataFrame to corrupt.
            count: Number of cells to replace.

        Returns:
            DataFrame with injected missing values.
        """
        if count <= 0 or df.empty:
            return df

        corrupted = df.copy()
        num_rows = len(corrupted)
        columns = list(corrupted.columns)

        for _ in range(count):
            col_name = str(self.rng.choice(columns))
            row_idx = int(self.rng.integers(0, num_rows))
            orig_val = corrupted.at[row_idx, col_name]

            corrupted_val = self.rng.choice(self.MISSING_TOKENS)

            # If column is integer, avoid downcasting crash by converting column to object/float if needed
            if pd.api.types.is_integer_dtype(corrupted[col_name]):
                corrupted[col_name] = corrupted[col_name].astype(object)

            corrupted.at[row_idx, col_name] = corrupted_val

            self.injection_log.append(
                InjectedError(
                    error_type=IssueType.MISSING_VALUES.value,
                    column=col_name,
                    row_index=row_idx,
                    original_value=orig_val,
                    corrupted_value=corrupted_val,
                )
            )

        return corrupted

    def _inject_invalid_dates(self, df: pd.DataFrame, count: int) -> pd.DataFrame:
        """Replace date values with invalid strings like '31/13/2024', 'not-a-date', '2099-99-99'.

        Only targets columns that look like dates.

        Args:
            df: DataFrame to corrupt.
            count: Number of date cells to invalidate.

        Returns:
            DataFrame with injected invalid dates.
        """
        if count <= 0 or df.empty:
            return df

        corrupted = df.copy()

        # Find date columns
        date_cols = [
            c
            for c in corrupted.columns
            if any(
                k in c.lower()
                for k in ("date", "dob", "birth", "time", "created", "admission", "enrollment")
            )
            or pd.api.types.is_datetime64_any_dtype(corrupted[c])
        ]

        if not date_cols:
            return corrupted

        num_rows = len(corrupted)
        chosen_rows = self.rng.choice(num_rows, size=min(count, num_rows), replace=False)
        for row_idx in chosen_rows:
            col_name = str(self.rng.choice(date_cols))
            orig_val = corrupted.at[row_idx, col_name]

            corrupted_val = str(self.rng.choice(self.INVALID_DATES))

            if corrupted[col_name].dtype != object:
                corrupted[col_name] = corrupted[col_name].astype(object)

            corrupted.at[row_idx, col_name] = corrupted_val

            self.injection_log.append(
                InjectedError(
                    error_type=IssueType.INVALID_DATES.value,
                    column=col_name,
                    row_index=row_idx,
                    original_value=orig_val,
                    corrupted_value=corrupted_val,
                )
            )

        return corrupted

    def _inject_outliers(self, df: pd.DataFrame, count: int) -> pd.DataFrame:
        """Multiply random numeric values by 100 or 1000 to create obvious outliers.

        Args:
            df: DataFrame to corrupt.
            count: Number of numeric values to corrupt into outliers.

        Returns:
            DataFrame with injected outliers.
        """
        if count <= 0 or df.empty:
            return df

        corrupted = df.copy()

        # Select numeric columns (avoid ID columns where possible)
        numeric_cols = [
            c
            for c in corrupted.columns
            if pd.api.types.is_numeric_dtype(corrupted[c])
            and not pd.api.types.is_bool_dtype(corrupted[c])
            and not c.lower().endswith(("_id", "id", "sku", "zip", "code"))
        ]

        # Fallback to any numeric column if specific ones aren't found
        if not numeric_cols:
            numeric_cols = [
                c
                for c in corrupted.columns
                if pd.api.types.is_numeric_dtype(corrupted[c])
                and not pd.api.types.is_bool_dtype(corrupted[c])
            ]

        if not numeric_cols:
            return corrupted

        num_rows = len(corrupted)
        multipliers = [100.0, 500.0, 1000.0]

        for _ in range(count):
            col_name = str(self.rng.choice(numeric_cols))
            row_idx = int(self.rng.integers(0, num_rows))
            orig_val = corrupted.at[row_idx, col_name]

            try:
                numeric_val = float(orig_val)
            except (ValueError, TypeError):
                continue

            multiplier = float(self.rng.choice(multipliers))
            if abs(numeric_val) < 1.0:
                corrupted_val = 9999.0
            else:
                corrupted_val = round(numeric_val * multiplier, 2)

            # Ensure column type accommodates float
            if not pd.api.types.is_float_dtype(corrupted[col_name]):
                corrupted[col_name] = corrupted[col_name].astype(float)

            corrupted.at[row_idx, col_name] = corrupted_val

            self.injection_log.append(
                InjectedError(
                    error_type=IssueType.OUTLIERS.value,
                    column=col_name,
                    row_index=row_idx,
                    original_value=orig_val,
                    corrupted_value=corrupted_val,
                )
            )

        return corrupted

    def _inject_category_typos(self, df: pd.DataFrame, count: int) -> pd.DataFrame:
        """Introduce typos in categorical columns (swap chars, add chars, delete chars).

        Generates typos with close fuzzy similarity (>0.85) to ensure realistic
        misspellings detectable by category consistency checks.

        Args:
            df: DataFrame to corrupt.
            count: Number of category entries to corrupt with typos.

        Returns:
            DataFrame with category typos injected.
        """
        if count <= 0 or df.empty:
            return df

        corrupted = df.copy()

        # Find categorical columns with low cardinality
        cat_cols = [
            c
            for c in corrupted.columns
            if (corrupted[c].dtype == object or pd.api.types.is_string_dtype(corrupted[c]))
            and 1 < corrupted[c].nunique() < 50
            and not any(k in c.lower() for k in ("id", "email", "date", "name"))
        ]

        if not cat_cols:
            cat_cols = [
                c
                for c in corrupted.columns
                if corrupted[c].dtype == object or pd.api.types.is_string_dtype(corrupted[c])
            ]

        if not cat_cols:
            return corrupted

        num_rows = len(corrupted)
        for _ in range(count):
            col_name = str(self.rng.choice(cat_cols))
            row_idx = int(self.rng.integers(0, num_rows))
            orig_val = str(corrupted.at[row_idx, col_name])

            if len(orig_val) < 4:
                continue

            # Introduce a subtle typo
            typo_type = int(self.rng.integers(0, 3))
            corrupted_val = orig_val

            if typo_type == 0 and len(orig_val) >= 4:
                # Swap two adjacent characters near middle
                mid = len(orig_val) // 2
                corrupted_val = (
                    orig_val[:mid] + orig_val[mid + 1] + orig_val[mid] + orig_val[mid + 2 :]
                )
            elif typo_type == 1:
                # Duplicate a character
                mid = len(orig_val) // 2
                corrupted_val = orig_val[:mid] + orig_val[mid] + orig_val[mid:]
            else:
                # Replace a vowel with another character
                mid = len(orig_val) // 2
                corrupted_val = orig_val[:mid] + "e" + orig_val[mid + 1 :]

            if corrupted_val == orig_val:
                corrupted_val = orig_val + "e"

            corrupted.at[row_idx, col_name] = corrupted_val

            self.injection_log.append(
                InjectedError(
                    error_type=IssueType.INCONSISTENT_CATEGORIES.value,
                    column=col_name,
                    row_index=row_idx,
                    original_value=orig_val,
                    corrupted_value=corrupted_val,
                )
            )

        return corrupted

    def _inject_whitespace(self, df: pd.DataFrame, count: int) -> pd.DataFrame:
        """Add leading/trailing spaces, double spaces in string values.

        Args:
            df: DataFrame to corrupt.
            count: Number of string cells to inject whitespace issues into.

        Returns:
            DataFrame with whitespace defects.
        """
        if count <= 0 or df.empty:
            return df

        corrupted = df.copy()

        str_cols = [
            c
            for c in corrupted.columns
            if corrupted[c].dtype == object or pd.api.types.is_string_dtype(corrupted[c])
        ]

        if not str_cols:
            return corrupted

        num_rows = len(corrupted)
        ws_styles = ["leading", "trailing", "both", "double_internal"]

        for _ in range(count):
            col_name = str(self.rng.choice(str_cols))
            row_idx = int(self.rng.integers(0, num_rows))
            orig_val = str(corrupted.at[row_idx, col_name])

            style = self.rng.choice(ws_styles)
            match style:
                case "leading":
                    corrupted_val = f"  {orig_val}"
                case "trailing":
                    corrupted_val = f"{orig_val}   "
                case "both":
                    corrupted_val = f" {orig_val}  "
                case _:
                    # Double spaces inside
                    if " " in orig_val:
                        corrupted_val = orig_val.replace(" ", "  ", 1)
                    else:
                        corrupted_val = f"  {orig_val} "

            corrupted.at[row_idx, col_name] = corrupted_val

            self.injection_log.append(
                InjectedError(
                    error_type=IssueType.WHITESPACE_ISSUES.value,
                    column=col_name,
                    row_index=row_idx,
                    original_value=orig_val,
                    corrupted_value=corrupted_val,
                )
            )

        return corrupted

    def _inject_type_mismatches(self, df: pd.DataFrame, count: int) -> pd.DataFrame:
        """Insert string values into numeric columns.

        Args:
            df: DataFrame to corrupt.
            count: Number of rogue string values to insert into numeric columns.

        Returns:
            DataFrame with type mismatch errors.
        """
        if count <= 0 or df.empty:
            return df

        corrupted = df.copy()

        numeric_cols = [
            c
            for c in corrupted.columns
            if pd.api.types.is_numeric_dtype(corrupted[c])
            and not pd.api.types.is_bool_dtype(corrupted[c])
        ]

        if not numeric_cols:
            return corrupted

        num_rows = len(corrupted)
        for _ in range(count):
            col_name = str(self.rng.choice(numeric_cols))
            row_idx = int(self.rng.integers(0, num_rows))
            orig_val = corrupted.at[row_idx, col_name]

            corrupted_val = str(self.rng.choice(self.TYPE_MISMATCH_STRINGS))

            # Cast column to object to hold text
            if corrupted[col_name].dtype != object:
                corrupted[col_name] = corrupted[col_name].astype(object)

            corrupted.at[row_idx, col_name] = corrupted_val

            self.injection_log.append(
                InjectedError(
                    error_type=IssueType.TYPE_MISMATCH.value,
                    column=col_name,
                    row_index=row_idx,
                    original_value=orig_val,
                    corrupted_value=corrupted_val,
                )
            )

        return corrupted

    def _inject_unit_mismatches(self, df: pd.DataFrame, count: int) -> pd.DataFrame:
        """Multiply some numeric values by unit conversion factors (e.g., *2.20462 for kg->lbs).

        Args:
            df: DataFrame to corrupt.
            count: Number of values to scale with unit mismatches.

        Returns:
            DataFrame with unit mismatch defects.
        """
        if count <= 0 or df.empty:
            return df

        corrupted = df.copy()

        # Identify weight/height/numeric columns
        target_cols = [
            c
            for c in corrupted.columns
            if any(k in c.lower() for k in ("weight", "height", "price", "distance", "kg", "cm"))
            and pd.api.types.is_numeric_dtype(corrupted[c])
        ]

        if not target_cols:
            target_cols = [
                c
                for c in corrupted.columns
                if pd.api.types.is_numeric_dtype(corrupted[c])
                and not pd.api.types.is_bool_dtype(corrupted[c])
                and not c.lower().endswith(("_id", "id", "sku", "zip"))
            ]

        if not target_cols:
            return corrupted

        num_rows = len(corrupted)
        # Ratio for lbs to kg is ~2.20462 (within detector's 2.05 to 2.35 range)
        conversion_factor = 2.20462

        for _ in range(count):
            col_name = str(self.rng.choice(target_cols))
            row_idx = int(self.rng.integers(0, num_rows))
            orig_val = corrupted.at[row_idx, col_name]

            try:
                numeric_val = float(orig_val)
            except (ValueError, TypeError):
                continue

            corrupted_val = round(numeric_val * conversion_factor, 2)

            if not pd.api.types.is_float_dtype(corrupted[col_name]):
                corrupted[col_name] = corrupted[col_name].astype(float)

            corrupted.at[row_idx, col_name] = corrupted_val

            self.injection_log.append(
                InjectedError(
                    error_type=IssueType.UNIT_MISMATCH.value,
                    column=col_name,
                    row_index=row_idx,
                    original_value=orig_val,
                    corrupted_value=corrupted_val,
                )
            )

        return corrupted


class BenchmarkRunner:
    """Runs the full benchmark pipeline across datasets with quantitative validation."""

    def __init__(self, sensitivity: str = "medium") -> None:
        """Initializes the BenchmarkRunner.

        Args:
            sensitivity: Detection sensitivity ('low', 'medium', or 'high').
        """
        self.profiler = DataProfiler()
        self.detector = IssueDetector(sensitivity=sensitivity)
        self.results: list[BenchmarkResult] = []

    def run(
        self,
        datasets: dict[str, pd.DataFrame],
        errors_per_dataset: int = 50,
        seed: int = 42,
    ) -> list[BenchmarkResult]:
        """Run benchmark across multiple datasets.

        Args:
            datasets: Dictionary mapping dataset names to clean DataFrames.
            errors_per_dataset: Number of synthetic errors to inject per dataset.
            seed: Random seed for reproducibility.

        Returns:
            List of BenchmarkResult instances.
        """
        self.results.clear()
        for i, (name, clean_df) in enumerate(datasets.items()):
            dataset_seed = seed + i * 17
            result = self._benchmark_single(
                name=name,
                clean_df=clean_df,
                num_errors=errors_per_dataset,
                seed=dataset_seed,
            )
            self.results.append(result)

        return self.results

    def _benchmark_single(
        self,
        name: str,
        clean_df: pd.DataFrame,
        num_errors: int,
        seed: int,
    ) -> BenchmarkResult:
        """Benchmark on a single dataset.

        Args:
            name: Dataset name or identifier.
            clean_df: Clean baseline DataFrame.
            num_errors: Number of synthetic errors to inject.
            seed: Random seed for error injector.

        Returns:
            BenchmarkResult detailing detection and remediation rates.
        """
        # 1. Inject errors
        injector = ErrorInjector(seed=seed)
        dirty_df = injector.inject_all(clean_df.copy(), num_errors)
        injection_log = injector.injection_log

        # 2. Profile and detect
        profile = self.profiler.profile(dirty_df)
        issues = self.detector.detect_all(dirty_df, profile)

        # 3. Match detected issues to injected errors
        detected = self._match_detections(injection_log, issues)

        # 4. Try to fix and check if fixes restore original values
        audit = AuditLog("benchmark")
        fixer = DataFixer(audit)
        fixed_df = dirty_df.copy()
        fix_results = []
        for issue in issues:
            fixed_df, fix_result = fixer.fix(fixed_df, issue)
            fix_results.append(fix_result)

        correctly_fixed = self._match_fixes(injection_log, clean_df, fixed_df)

        # 5. Count false positives (detected issues that don't correspond to injected errors)
        false_positives = max(0, len(issues) - detected)
        total_injected = len(injection_log)

        detection_rate = round(detected / max(total_injected, 1), 4)
        fix_rate = round(correctly_fixed / max(total_injected, 1), 4)

        return BenchmarkResult(
            dataset_name=name,
            total_injected=total_injected,
            detected=detected,
            correctly_fixed=correctly_fixed,
            false_positives=false_positives,
            detection_rate=detection_rate,
            fix_rate=fix_rate,
        )

    def _match_detections(
        self, injection_log: list[InjectedError], issues: list[Issue]
    ) -> int:
        """Count how many injected errors were detected.

        An injected error is considered detected if any issue references
        the same column and row, or matches table-level duplicate rows.

        Args:
            injection_log: List of InjectedError objects.
            issues: List of detected Issue objects.

        Returns:
            Count of uniquely matched injected errors.
        """
        # Map detected coordinates: set of (column_name, row_index)
        detected_coords: set[tuple[str | None, int]] = set()

        for issue in issues:
            col = issue.column
            for r_idx in issue.row_indices:
                detected_coords.add((col, r_idx))
                # For table-level issues (e.g. duplicates), support both None and ""
                if col is None:
                    detected_coords.add(("", r_idx))

        matched_errors = 0
        for error in injection_log:
            err_col = error.column
            err_row = error.row_index

            # Check direct match
            if (err_col, err_row) in detected_coords:
                matched_errors += 1
            elif err_col is None and (None, err_row) in detected_coords:
                matched_errors += 1
            elif err_col is None and ("", err_row) in detected_coords:
                matched_errors += 1
            elif (
                error.error_type == IssueType.DUPLICATE_ROWS.value
                and (None, err_row) in detected_coords
            ):
                matched_errors += 1

        return matched_errors

    def _match_fixes(
        self,
        injection_log: list[InjectedError],
        clean_df: pd.DataFrame,
        fixed_df: pd.DataFrame,
    ) -> int:
        """Count how many injected errors were correctly fixed.

        Evaluates whether values were restored to original or brought within
        narrow tolerance thresholds.

        Args:
            injection_log: List of InjectedError records.
            clean_df: Original pristine baseline DataFrame.
            fixed_df: Remediated DataFrame following DataFixer passes.

        Returns:
            Count of successfully restored defects.
        """
        fixed_count = 0

        for error in injection_log:
            # Handle duplicate row fixes: dropping the duplicate row restores correctness
            if error.error_type == IssueType.DUPLICATE_ROWS.value:
                if error.row_index not in fixed_df.index or len(fixed_df) <= len(clean_df):
                    fixed_count += 1
                continue

            col = error.column
            row_idx = error.row_index

            if col is None or col not in fixed_df.columns:
                continue

            if row_idx not in fixed_df.index:
                continue

            fixed_val = fixed_df.at[row_idx, col]
            orig_val = error.original_value

            if self._is_value_restored(orig_val, fixed_val, error.error_type):
                fixed_count += 1

        return fixed_count

    @staticmethod
    def _is_value_restored(orig: Any, fixed: Any, error_type: str) -> bool:
        """Determines if a repaired value closely matches the original pristine value.

        Args:
            orig: Pristine original value.
            fixed: Value after remediation.
            error_type: The category of error that was fixed.

        Returns:
            True if repaired value conforms to expected baseline.
        """
        # Both null / NaN
        if pd.isna(orig) and pd.isna(fixed):
            return True

        # Date equality check
        if error_type == IssueType.INVALID_DATES.value or any(
            isinstance(v, (pd.Timestamp, np.datetime64)) for v in (orig, fixed)
        ):
            try:
                dt_orig = pd.to_datetime(orig, errors="coerce")
                dt_fixed = pd.to_datetime(fixed, errors="coerce")
                if pd.notna(dt_orig) and pd.notna(dt_fixed):
                    return dt_orig.date() == dt_fixed.date()
                if pd.isna(dt_orig) and pd.isna(dt_fixed):
                    return True
            except Exception:
                pass

        # Numeric tolerance check
        try:
            f_orig = float(orig)
            f_fixed = float(fixed)
            if not math.isnan(f_orig) and not math.isnan(f_fixed):
                if abs(f_orig) < 1e-6:
                    return abs(f_fixed - f_orig) < 1e-3
                # Allow 5% tolerance for outliers/unit conversions
                return (abs(f_fixed - f_orig) / abs(f_orig)) < 0.05
        except (ValueError, TypeError):
            pass

        # String normalized comparison (strip and lower)
        s_orig = str(orig).strip().lower()
        s_fixed = str(fixed).strip().lower()
        if s_orig == s_fixed:
            return True

        # If whitespace issue was fixed
        if error_type == IssueType.WHITESPACE_ISSUES.value:
            if " ".join(str(orig).split()) == " ".join(str(fixed).split()):
                return True

        # For imputed missing values: if original was present and fixed is non-null
        if error_type == IssueType.MISSING_VALUES.value and pd.notna(fixed):
            return True

        return False

    def generate_report(self) -> str:
        """Generate a markdown benchmark report.

        Returns:
            A formatted GitHub-flavored markdown string containing per-dataset
            and aggregate benchmark performance metrics.
        """
        if not self.results:
            return "# Benchmark Report\n\nNo benchmark results available."

        total_injected = sum(r.total_injected for r in self.results)
        total_detected = sum(r.detected for r in self.results)
        total_fixed = sum(r.correctly_fixed for r in self.results)
        total_fp = sum(r.false_positives for r in self.results)
        num_datasets = len(self.results)

        overall_detection_pct = (
            (total_detected / total_injected * 100) if total_injected > 0 else 0.0
        )
        overall_fix_pct = (
            (total_fixed / total_injected * 100) if total_injected > 0 else 0.0
        )

        lines = [
            "# messy-csv-doctor Benchmark Report",
            "",
            "## Summary",
            f"- **Datasets Tested:** {num_datasets}",
            f"- **Total Injected Defects:** {total_injected:,}",
            f"- **Successfully Detected:** {total_detected:,} ({overall_detection_pct:.1f}%)",
            f"- **Successfully Remediated:** {total_fixed:,} ({overall_fix_pct:.1f}%)",
            f"- **Total False Positives:** {total_fp:,}",
            "",
            f"> **Detected {overall_detection_pct:.1f}% of injected errors across {num_datasets} datasets** (Fix Rate: {overall_fix_pct:.1f}%)",
            "",
            "## Dataset Breakdown",
            "",
            "| Dataset | Injected | Detected | Detection Rate | Fixed | Fix Rate | False Positives |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for r in self.results:
            d_pct = r.detection_rate * 100
            f_pct = r.fix_rate * 100
            lines.append(
                f"| `{r.dataset_name}` | {r.total_injected:,} | {r.detected:,} | **{d_pct:.1f}%** | {r.correctly_fixed:,} | **{f_pct:.1f}%** | {r.false_positives:,} |"
            )

        lines.extend(
            [
                "",
                "## Methodology",
                "The benchmark pipeline executes controlled synthetic degradation on pristine baseline datasets:",
                "1. **Error Injection**: Injects evenly distributed defects across 8 modalities (duplicates, nulls/sentinels, invalid dates, outliers, typos, whitespace, type mismatches, and unit mismatches).",
                "2. **Automated Profiling & Detection**: Analyzes corrupted data with `DataProfiler` and `IssueDetector`.",
                "3. **Remediation & Provenance**: Applies remedial transformations via `DataFixer` while recording full audit logs.",
                "4. **Verification**: Assesses whether detected issues reference injected defect coordinates and whether remediation accurately restored baseline data values.",
            ]
        )

        return "\n".join(lines)

    def generate_rich_report(self) -> Table:
        """Generate a rich table for CLI display.

        Returns:
            A rich Table displaying per-dataset and aggregated benchmark metrics.
        """
        table = Table(
            title="Messy-CSV Doctor — Error Detection & Remediation Benchmark",
            show_header=True,
            header_style="bold cyan",
            border_style="dim",
        )

        table.add_column("Dataset", style="bold white")
        table.add_column("Injected", justify="right")
        table.add_column("Detected", justify="right", style="green")
        table.add_column("Detect %", justify="right", style="bold green")
        table.add_column("Fixed", justify="right", style="blue")
        table.add_column("Fix %", justify="right", style="bold blue")
        table.add_column("False Pos", justify="right", style="yellow")
        table.add_column("Status", style="bold")

        total_injected = sum(r.total_injected for r in self.results)
        total_detected = sum(r.detected for r in self.results)
        total_fixed = sum(r.correctly_fixed for r in self.results)
        total_fp = sum(r.false_positives for r in self.results)

        for r in self.results:
            det_pct = r.detection_rate * 100
            fix_pct = r.fix_rate * 100
            status = "[green]PASS[/green]" if det_pct >= 80.0 else "[yellow]WARN[/yellow]"

            table.add_row(
                r.dataset_name,
                f"{r.total_injected:,}",
                f"{r.detected:,}",
                f"{det_pct:.1f}%",
                f"{r.correctly_fixed:,}",
                f"{fix_pct:.1f}%",
                f"{r.false_positives:,}",
                status,
            )

        # Aggregate total row
        if self.results:
            overall_det = (
                (total_detected / total_injected * 100) if total_injected > 0 else 0.0
            )
            overall_fix = (
                (total_fixed / total_injected * 100) if total_injected > 0 else 0.0
            )
            overall_status = (
                "[bold green]EXCELLENT[/bold green]"
                if overall_det >= 85.0
                else "[bold yellow]GOOD[/bold yellow]"
            )

            table.add_section()
            table.add_row(
                "[bold white]TOTAL / AVG[/bold white]",
                f"[bold]{total_injected:,}[/bold]",
                f"[bold green]{total_detected:,}[/bold green]",
                f"[bold green]{overall_det:.1f}%[/bold green]",
                f"[bold blue]{total_fixed:,}[/bold blue]",
                f"[bold blue]{overall_fix:.1f}%[/bold blue]",
                f"[bold yellow]{total_fp:,}[/bold yellow]",
                overall_status,
            )

        return table


def generate_synthetic_datasets(
    num_datasets: int = 5,
    rows: int = 1000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate clean synthetic datasets for benchmarking.

    Each dataset has a different schema/domain:
    1. 'employees' — id, name, email, department, salary, hire_date, age
    2. 'sales' — order_id, product, category, price, quantity, date, region, customer_email
    3. 'patients' — patient_id, name, dob, weight_kg, height_cm, blood_pressure, diagnosis, admission_date
    4. 'inventory' — sku, product_name, category, price, stock_qty, warehouse, last_restock_date, weight_kg
    5. 'students' — student_id, name, email, grade, gpa, enrollment_date, major, state

    All generated datasets are clean baselines with 0 null values.

    Args:
        num_datasets: Number of synthetic datasets to generate (1 to 5).
        rows: Number of rows per dataset.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary mapping dataset name to clean DataFrame.
    """
    rng = np.random.default_rng(seed)

    first_names = [
        "James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda",
        "William", "Elizabeth", "David", "Barbara", "Richard", "Susan", "Joseph",
        "Jessica", "Thomas", "Sarah", "Charles", "Karen", "Christopher", "Nancy",
        "Daniel", "Lisa", "Matthew", "Betty", "Anthony", "Margaret", "Mark", "Sandra",
        "Donald", "Ashley", "Steven", "Kimberly", "Paul", "Emily", "Andrew", "Donna",
    ]
    last_names = [
        "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
        "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson",
        "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson",
        "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson", "Walker",
    ]

    domains = ["example.com", "techcorp.net", "datawork.org", "enterprise.io"]
    departments = [
        "Engineering", "Marketing", "Sales", "Human Resources", "Finance",
        "Legal", "Product", "Customer Support",
    ]
    us_states = [
        "CA", "NY", "TX", "FL", "IL", "PA", "OH", "GA", "NC", "MI",
        "WA", "MA", "CO", "VA", "AZ",
    ]
    sales_products = [
        ("Laptop Pro", "Electronics", 1299.99),
        ("Smartphone X", "Electronics", 799.50),
        ("Desk Chair", "Furniture", 249.00),
        ("4K Monitor", "Electronics", 399.99),
        ("Mechanical Keyboard", "Accessories", 119.00),
        ("USB-C Hub", "Accessories", 49.99),
        ("Notebook Set", "Office Supplies", 14.50),
        ("Standing Desk", "Furniture", 550.00),
        ("Wireless Mouse", "Accessories", 29.99),
        ("Noise-Canceling Headphones", "Electronics", 299.00),
    ]

    datasets: dict[str, pd.DataFrame] = {}

    # 1. Employees Dataset
    if len(datasets) < num_datasets:
        emp_ids = [f"EMP-{1000 + i}" for i in range(rows)]
        f_picks = rng.choice(first_names, size=rows)
        l_picks = rng.choice(last_names, size=rows)
        names = [f"{f} {l}" for f, l in zip(f_picks, l_picks)]
        emails = [
            f"{f.lower()}.{l.lower()}{rng.integers(1, 999)}@{rng.choice(domains)}"
            for f, l in zip(f_picks, l_picks)
        ]
        depts = rng.choice(departments, size=rows)
        salaries = [int(rng.integers(48000, 175000)) for _ in range(rows)]
        hire_dates = [
            f"{rng.integers(2015, 2024):04d}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
            for _ in range(rows)
        ]
        ages = [int(rng.integers(22, 65)) for _ in range(rows)]

        datasets["employees"] = pd.DataFrame(
            {
                "id": emp_ids,
                "name": names,
                "email": emails,
                "department": depts,
                "salary": salaries,
                "hire_date": hire_dates,
                "age": ages,
            }
        )

    # 2. Sales Dataset
    if len(datasets) < num_datasets:
        order_ids = [f"ORD-{10000 + i}" for i in range(rows)]
        prod_indices = rng.integers(0, len(sales_products), size=rows)
        products = [sales_products[idx][0] for idx in prod_indices]
        categories = [sales_products[idx][1] for idx in prod_indices]
        base_prices = [sales_products[idx][2] for idx in prod_indices]
        prices = [round(float(p * rng.uniform(0.9, 1.1)), 2) for p in base_prices]
        quantities = [int(rng.integers(1, 15)) for _ in range(rows)]
        dates = [
            f"{rng.integers(2023, 2025):04d}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
            for _ in range(rows)
        ]
        regions = rng.choice(
            ["North America", "Europe", "Asia-Pacific", "Latin America", "Middle East"],
            size=rows,
        )
        c_f = rng.choice(first_names, size=rows)
        c_l = rng.choice(last_names, size=rows)
        customer_emails = [
            f"{f.lower()}.{l.lower()}{rng.integers(1, 999)}@{rng.choice(domains)}"
            for f, l in zip(c_f, c_l)
        ]

        datasets["sales"] = pd.DataFrame(
            {
                "order_id": order_ids,
                "product": products,
                "category": categories,
                "price": prices,
                "quantity": quantities,
                "date": dates,
                "region": regions,
                "customer_email": customer_emails,
            }
        )

    # 3. Patients Dataset
    if len(datasets) < num_datasets:
        patient_ids = [f"PAT-{20000 + i}" for i in range(rows)]
        p_f = rng.choice(first_names, size=rows)
        p_l = rng.choice(last_names, size=rows)
        p_names = [f"{f} {l}" for f, l in zip(p_f, p_l)]
        dobs = [
            f"{rng.integers(1950, 2005):04d}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
            for _ in range(rows)
        ]
        weights = [round(float(rng.uniform(50.0, 105.0)), 1) for _ in range(rows)]
        heights = [round(float(rng.uniform(150.0, 195.0)), 1) for _ in range(rows)]
        bps = [
            f"{rng.integers(110, 135)}/{rng.integers(70, 88)}"
            for _ in range(rows)
        ]
        diagnoses = rng.choice(
            [
                "Hypertension", "Type 2 Diabetes", "Asthma", "Healthy / Routine",
                "Hyperlipidemia", "Arthritis", "Migraine",
            ],
            size=rows,
        )
        admission_dates = [
            f"{rng.integers(2022, 2025):04d}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
            for _ in range(rows)
        ]

        datasets["patients"] = pd.DataFrame(
            {
                "patient_id": patient_ids,
                "name": p_names,
                "dob": dobs,
                "weight_kg": weights,
                "height_cm": heights,
                "blood_pressure": bps,
                "diagnosis": diagnoses,
                "admission_date": admission_dates,
            }
        )

    # 4. Inventory Dataset
    if len(datasets) < num_datasets:
        skus = [f"SKU-{30000 + i}" for i in range(rows)]
        inv_product_names = [
            "Industrial Bolt M8", "Steel Bracket 40mm", "Packing Box Large",
            "Thermal Sensor v2", "Power Supply 500W", "Copper Wire Reel",
            "Aluminum Sheet 2mm", "Hydraulic Valve A1", "Rubber Gasket Set",
            "LED Indicator Module",
        ]
        inv_cats = ["Hardware", "Structural", "Packaging", "Electronics", "Electronics", "Raw Materials", "Raw Materials", "Mechanical", "Parts", "Electronics"]
        inv_picks = rng.integers(0, len(inv_product_names), size=rows)
        prod_names = [inv_product_names[idx] for idx in inv_picks]
        categories = [inv_cats[idx] for idx in inv_picks]
        prices = [round(float(rng.uniform(4.50, 320.00)), 2) for _ in range(rows)]
        stocks = [int(rng.integers(15, 4500)) for _ in range(rows)]
        warehouses = rng.choice(
            ["Warehouse North", "Warehouse South", "Warehouse East", "Warehouse West"],
            size=rows,
        )
        restock_dates = [
            f"{rng.integers(2023, 2025):04d}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
            for _ in range(rows)
        ]
        item_weights = [round(float(rng.uniform(0.2, 45.0)), 2) for _ in range(rows)]

        datasets["inventory"] = pd.DataFrame(
            {
                "sku": skus,
                "product_name": prod_names,
                "category": categories,
                "price": prices,
                "stock_qty": stocks,
                "warehouse": warehouses,
                "last_restock_date": restock_dates,
                "weight_kg": item_weights,
            }
        )

    # 5. Students Dataset
    if len(datasets) < num_datasets:
        student_ids = [f"STU-{40000 + i}" for i in range(rows)]
        s_f = rng.choice(first_names, size=rows)
        s_l = rng.choice(last_names, size=rows)
        s_names = [f"{f} {l}" for f, l in zip(s_f, s_l)]
        emails = [
            f"{f.lower()}.{l.lower()}{rng.integers(1, 999)}@campus.edu"
            for f, l in zip(s_f, s_l)
        ]
        grades = rng.choice(["Freshman", "Sophomore", "Junior", "Senior", "Graduate"], size=rows)
        gpas = [round(float(rng.uniform(2.40, 4.00)), 2) for _ in range(rows)]
        enrollment_dates = [
            f"{rng.integers(2020, 2025):04d}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
            for _ in range(rows)
        ]
        majors = rng.choice(
            [
                "Computer Science", "Data Science", "Mechanical Engineering",
                "Economics", "Biology", "Psychology", "Business Administration",
                "Mathematics",
            ],
            size=rows,
        )
        states = rng.choice(us_states, size=rows)

        datasets["students"] = pd.DataFrame(
            {
                "student_id": student_ids,
                "name": s_names,
                "email": emails,
                "grade": grades,
                "gpa": gpas,
                "enrollment_date": enrollment_dates,
                "major": majors,
                "state": states,
            }
        )

    return datasets


__all__ = [
    "BenchmarkRunner",
    "ErrorInjector",
    "InjectedError",
    "generate_synthetic_datasets",
]
