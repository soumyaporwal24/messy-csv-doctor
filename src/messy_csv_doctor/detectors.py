"""Issue detection engine for messy-csv-doctor.

Identifies data quality anomalies including duplicates, missing values, invalid dates,
statistical outliers, inconsistent categories, unit mismatches, whitespace issues,
and type mismatches across tabular datasets.
"""

from __future__ import annotations

import difflib
import re
import uuid
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .models import Issue, IssueType, ProfileReport, Severity
from .profiler import DataProfiler


class IssueDetector:
    """Detects multi-category data hygiene and schema issues in pandas DataFrames."""

    # Common missing value representation tokens
    SENTINEL_MISSING_TOKENS = {
        "",
        " ",
        "nan",
        "null",
        "none",
        "n/a",
        "na",
        "-",
        "--",
        "?",
        "undefined",
        "nil",
        "unknown",
        "missing",
        "#n/a",
        "n.a.",
        "inf",
        "-inf",
    }

    def __init__(self, sensitivity: str = "medium") -> None:
        """Initializes the IssueDetector with configurable sensitivity thresholds.

        Args:
            sensitivity: Detection sensitivity level ('low', 'medium', or 'high').
        """
        self.sensitivity = sensitivity.lower()

        # Adjust thresholds based on sensitivity
        if self.sensitivity == "high":
            self.iqr_multiplier = 2.0
            self.z_threshold = 2.5
            self.fuzzy_threshold = 0.75
            self.missing_critical_pct = 30.0
            self.missing_high_pct = 10.0
            self.missing_medium_pct = 2.0
        elif self.sensitivity == "low":
            self.iqr_multiplier = 3.5
            self.z_threshold = 3.5
            self.fuzzy_threshold = 0.90
            self.missing_critical_pct = 60.0
            self.missing_high_pct = 30.0
            self.missing_medium_pct = 10.0
        else:  # medium
            self.iqr_multiplier = 3.0
            self.z_threshold = 3.0
            self.fuzzy_threshold = 0.85
            self.missing_critical_pct = 50.0
            self.missing_high_pct = 20.0
            self.missing_medium_pct = 5.0

    def detect_all(
        self, df: pd.DataFrame, profile: ProfileReport | None = None
    ) -> list[Issue]:
        """Runs all issue detectors against the provided DataFrame.

        Args:
            df: The pandas DataFrame to inspect.
            profile: Optional pre-computed ProfileReport. If None, one will be generated.

        Returns:
            A list of detected Issue models.
        """
        if profile is None:
            profile = DataProfiler().profile(df)

        issues: list[Issue] = []

        if df.empty:
            return issues

        issues.extend(self._detect_duplicates(df))
        issues.extend(self._detect_missing_values(df))
        issues.extend(self._detect_invalid_dates(df, profile))
        issues.extend(self._detect_outliers(df, profile))
        issues.extend(self._detect_inconsistent_categories(df, profile))
        issues.extend(self._detect_unit_mismatches(df, profile))
        issues.extend(self._detect_whitespace_issues(df))
        issues.extend(self._detect_type_mismatches(df, profile))

        return issues

    def _detect_duplicates(self, df: pd.DataFrame) -> list[Issue]:
        """Detects exact duplicate rows in the DataFrame."""
        issues: list[Issue] = []
        dup_mask = df.duplicated(keep="first")
        dup_count = int(dup_mask.sum())

        if dup_count > 0:
            dup_indices = [int(i) for i in df.index[dup_mask].tolist()]
            dup_pct = (dup_count / len(df)) * 100

            if dup_pct >= 20.0:
                severity = Severity.CRITICAL
            elif dup_pct >= 5.0:
                severity = Severity.HIGH
            else:
                severity = Severity.MEDIUM

            # Extract sample of duplicated rows
            sample_rows = df[dup_mask].head(5).to_dict(orient="records")
            current_values = [str(r) for r in sample_rows]

            issue = Issue(
                issue_id=f"dup_rows_{uuid.uuid4().hex[:8]}",
                issue_type=IssueType.DUPLICATE_ROWS,
                severity=severity,
                column=None,
                row_indices=dup_indices,
                description=f"Found {dup_count} duplicate row(s) ({dup_pct:.1f}% of dataset).",
                current_values=current_values[:10],
                suggested_fix="Drop duplicate rows, preserving first occurrence.",
                fix_function="_fix_duplicates",
                metadata={"duplicate_count": dup_count, "duplicate_pct": dup_pct},
            )
            issues.append(issue)

        return issues

    def _detect_missing_values(self, df: pd.DataFrame) -> list[Issue]:
        """Detects standard nulls and sentinel strings (e.g. 'N/A', 'none', '-') in columns."""
        issues: list[Issue] = []
        total_rows = len(df)

        for col in df.columns:
            series = df[col]
            missing_mask = series.isna()

            # Check sentinel tokens for object/string columns
            sentinel_mask = pd.Series(False, index=df.index)
            if series.dtype == object or pd.api.types.is_string_dtype(series):
                clean_str = series.dropna().astype(str).str.strip().str.lower()
                sentinel_matches = clean_str.isin(self.SENTINEL_MISSING_TOKENS)
                sentinel_mask.loc[sentinel_matches.index] = sentinel_matches

            combined_mask = missing_mask | sentinel_mask
            missing_count = int(combined_mask.sum())

            if missing_count > 0:
                missing_indices = [int(i) for i in df.index[combined_mask].tolist()]
                missing_pct = round((missing_count / total_rows) * 100, 2)

                if missing_pct >= self.missing_critical_pct:
                    severity = Severity.CRITICAL
                elif missing_pct >= self.missing_high_pct:
                    severity = Severity.HIGH
                elif missing_pct >= self.missing_medium_pct:
                    severity = Severity.MEDIUM
                else:
                    severity = Severity.LOW

                # Sample problematic values
                sample_vals = series[combined_mask].head(10).tolist()
                clean_sample = [
                    "NaN" if pd.isna(v) else repr(str(v)) for v in sample_vals
                ]

                is_numeric = pd.api.types.is_numeric_dtype(series)
                imputation_method = "median" if is_numeric else "mode"
                suggested_fix = (
                    f"Impute {missing_count} missing values ({missing_pct}%) using {imputation_method} "
                    f"or remove rows/column if imputation is unsuitable."
                )

                issue = Issue(
                    issue_id=f"missing_{col}_{uuid.uuid4().hex[:6]}",
                    issue_type=IssueType.MISSING_VALUES,
                    severity=severity,
                    column=str(col),
                    row_indices=missing_indices,
                    description=f"Column '{col}' has {missing_count} missing/sentinel values ({missing_pct}%).",
                    current_values=clean_sample,
                    suggested_fix=suggested_fix,
                    fix_function="_fix_missing_values",
                    metadata={
                        "missing_count": missing_count,
                        "missing_pct": missing_pct,
                        "is_numeric": is_numeric,
                    },
                )
                issues.append(issue)

        return issues

    def _detect_invalid_dates(
        self, df: pd.DataFrame, profile: ProfileReport
    ) -> list[Issue]:
        """Detects unparseable dates, future dates, and pre-1900 dates."""
        issues: list[Issue] = []
        current_year = datetime.now().year

        for col, col_prof in profile.columns.items():
            if col not in df.columns:
                continue

            series = df[col]
            is_date_col = (
                col_prof.inferred_type in ("date", "datetime")
                or pd.api.types.is_datetime64_any_dtype(series)
                or any(
                    token in col.lower()
                    for token in ("date", "timestamp", "dob", "birth", "created_at", "updated_at")
                )
            )

            if not is_date_col:
                continue

            invalid_indices: list[int] = []
            invalid_samples: list[Any] = []
            non_null_series = series.dropna()

            if pd.api.types.is_datetime64_any_dtype(series):
                for idx, val in non_null_series.items():
                    try:
                        year = val.year
                        if year < 1900 or year > (current_year + 5):
                            invalid_indices.append(int(idx))
                            if len(invalid_samples) < 10:
                                invalid_samples.append(str(val))
                    except Exception:
                        pass
            else:
                for idx, val in non_null_series.items():
                    val_str = str(val).strip()
                    if val_str.lower() in self.SENTINEL_MISSING_TOKENS:
                        continue
                    try:
                        parsed = pd.to_datetime(val_str, errors="raise")
                        if parsed.year < 1900 or parsed.year > (current_year + 5):
                            invalid_indices.append(int(idx))
                            if len(invalid_samples) < 10:
                                invalid_samples.append(val_str)
                    except Exception:
                        invalid_indices.append(int(idx))
                        if len(invalid_samples) < 10:
                            invalid_samples.append(val_str)

            if invalid_indices:
                invalid_count = len(invalid_indices)
                pct = round((invalid_count / len(df)) * 100, 2)
                severity = Severity.HIGH if pct > 10.0 else Severity.MEDIUM

                issue = Issue(
                    issue_id=f"date_{col}_{uuid.uuid4().hex[:6]}",
                    issue_type=IssueType.INVALID_DATES,
                    severity=severity,
                    column=col,
                    row_indices=invalid_indices,
                    description=f"Column '{col}' has {invalid_count} unparseable, pre-1900, or distant future date values.",
                    current_values=invalid_samples,
                    suggested_fix="Parse dates using adaptive formats and coerce unparseable/out-of-range dates to NaT.",
                    fix_function="_fix_invalid_dates",
                    metadata={"invalid_count": invalid_count, "invalid_pct": pct},
                )
                issues.append(issue)

        return issues

    def _detect_outliers(
        self, df: pd.DataFrame, profile: ProfileReport
    ) -> list[Issue]:
        """Detects statistical outliers in numeric columns using IQR and Z-score methods."""
        issues: list[Issue] = []

        for col, col_prof in profile.columns.items():
            if col not in df.columns:
                continue

            series = df[col]
            if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
                continue

            clean = pd.to_numeric(series, errors="coerce").dropna()
            if len(clean) < 8:
                continue

            q1 = float(clean.quantile(0.25))
            q3 = float(clean.quantile(0.75))
            iqr = q3 - q1

            outlier_indices: set[int] = set()
            lower_bound = q1 - (self.iqr_multiplier * iqr)
            upper_bound = q3 + (self.iqr_multiplier * iqr)

            if iqr > 0:
                iqr_outliers = clean[(clean < lower_bound) | (clean > upper_bound)]
                outlier_indices.update(iqr_outliers.index)

            # Z-score verification
            if len(clean) >= 10 and clean.std() > 0:
                try:
                    z_scores = np.abs(stats.zscore(clean, nan_policy="omit"))
                    z_mask = z_scores > self.z_threshold
                    z_outliers = clean[z_mask]
                    outlier_indices.update(z_outliers.index)
                except Exception:
                    pass

            if outlier_indices:
                sorted_indices = sorted(int(i) for i in outlier_indices)
                outlier_count = len(sorted_indices)
                outlier_pct = round((outlier_count / len(clean)) * 100, 2)

                if outlier_pct >= 5.0:
                    severity = Severity.HIGH
                elif outlier_pct >= 1.0:
                    severity = Severity.MEDIUM
                else:
                    severity = Severity.LOW

                sample_vals = [
                    round(float(clean.loc[idx]), 3)
                    for idx in sorted_indices[:10]
                    if idx in clean.index
                ]

                # Target clipping bounds for fixer
                clip_lower = round(q1 - 1.5 * iqr, 4) if iqr > 0 else lower_bound
                clip_upper = round(q3 + 1.5 * iqr, 4) if iqr > 0 else upper_bound

                issue = Issue(
                    issue_id=f"outlier_{col}_{uuid.uuid4().hex[:6]}",
                    issue_type=IssueType.OUTLIERS,
                    severity=severity,
                    column=col,
                    row_indices=sorted_indices,
                    description=f"Column '{col}' has {outlier_count} statistical outlier(s) ({outlier_pct}% of values).",
                    current_values=sample_vals,
                    suggested_fix=f"Clip extreme values to IQR bounds [{clip_lower:.2f}, {clip_upper:.2f}].",
                    fix_function="_fix_outliers",
                    metadata={
                        "lower_bound": clip_lower,
                        "upper_bound": clip_upper,
                        "outlier_count": outlier_count,
                        "q1": q1,
                        "q3": q3,
                        "iqr": iqr,
                    },
                )
                issues.append(issue)

        return issues

    def _detect_inconsistent_categories(
        self, df: pd.DataFrame, profile: ProfileReport
    ) -> list[Issue]:
        """Detects typos and casing inconsistencies in low-cardinality categorical columns."""
        issues: list[Issue] = []

        for col, col_prof in profile.columns.items():
            if col not in df.columns:
                continue

            series = df[col]
            if (
                col_prof.unique_count >= 100
                or col_prof.unique_count <= 1
                or col_prof.inferred_type in ("integer", "float", "date", "datetime")
            ):
                continue

            non_null = series.dropna().astype(str).str.strip()
            if non_null.empty:
                continue

            # Average length check: skip free-text paragraphs
            if non_null.str.len().mean() > 60:
                continue

            counts = non_null.value_counts()
            unique_vals = list(counts.index)

            # Map from typo string to canonical string
            typo_to_canonical: dict[str, str] = {}
            processed: set[str] = set()

            for i, val_a in enumerate(unique_vals):
                if val_a in processed:
                    continue
                for val_b in unique_vals[i + 1 :]:
                    if val_b in processed:
                        continue

                    # Exact match ignoring case
                    if val_a.lower() == val_b.lower() and val_a != val_b:
                        # More frequent value is canonical
                        canonical, typo = (
                            (val_a, val_b)
                            if counts[val_a] >= counts[val_b]
                            else (val_b, val_a)
                        )
                        typo_to_canonical[typo] = canonical
                        processed.add(typo)
                        continue

                    # Fuzzy string similarity
                    matcher = difflib.SequenceMatcher(
                        None, val_a.lower(), val_b.lower()
                    )
                    sim = matcher.ratio()

                    if sim >= self.fuzzy_threshold and min(len(val_a), len(val_b)) >= 4:
                        canonical, typo = (
                            (val_a, val_b)
                            if counts[val_a] >= counts[val_b]
                            else (val_b, val_a)
                        )
                        typo_to_canonical[typo] = canonical
                        processed.add(typo)

            if typo_to_canonical:
                affected_mask = non_null.isin(typo_to_canonical.keys())
                affected_indices = [
                    int(idx) for idx in non_null[affected_mask].index.tolist()
                ]

                mapping_preview = [
                    f"'{k}' -> '{v}'" for k, v in list(typo_to_canonical.items())[:5]
                ]

                issue = Issue(
                    issue_id=f"cat_{col}_{uuid.uuid4().hex[:6]}",
                    issue_type=IssueType.INCONSISTENT_CATEGORIES,
                    severity=Severity.MEDIUM,
                    column=col,
                    row_indices=affected_indices,
                    description=f"Column '{col}' has {len(typo_to_canonical)} inconsistent category variation(s) or typo(s).",
                    current_values=mapping_preview,
                    suggested_fix=f"Standardize categories using canonical mapping: {', '.join(mapping_preview)}.",
                    fix_function="_fix_inconsistent_categories",
                    metadata={
                        "mapping": typo_to_canonical,
                        "typo_count": len(affected_indices),
                    },
                )
                issues.append(issue)

        return issues

    def _detect_unit_mismatches(
        self, df: pd.DataFrame, profile: ProfileReport
    ) -> list[Issue]:
        """Detects mixed units (e.g., kg vs lbs, cm vs inches) in text or numeric columns."""
        issues: list[Issue] = []

        # Known unit pairs and conversion factors: (pattern, canonical_unit, factor_to_canonical)
        unit_groups = [
            # Weight: lbs to kg (1 lb ~ 0.453592 kg)
            {
                "units": {"kg": 1.0, "kgs": 1.0, "kilo": 1.0, "lbs": 0.453592, "lb": 0.453592},
                "target": "kg",
            },
            # Length: inches to cm (1 in = 2.54 cm)
            {
                "units": {"cm": 1.0, "m": 100.0, "in": 2.54, "inch": 2.54, "inches": 2.54, "ft": 30.48},
                "target": "cm",
            },
        ]

        unit_regex = re.compile(
            r"^\s*([+-]?\d+(?:\.\d+)?)\s*([a-zA-Z]+)\s*$"
        )

        for col in df.columns:
            series = df[col]
            non_null = series.dropna()
            if non_null.empty:
                continue

            # Case A: String column with embedded unit tokens (e.g. '70kg', '150lbs')
            if series.dtype == object or pd.api.types.is_string_dtype(series):
                extracted_units: dict[int, tuple[float, str]] = {}
                unit_counter: dict[str, int] = {}

                for idx, val in non_null.items():
                    m = unit_regex.match(str(val).strip())
                    if m:
                        num = float(m.group(1))
                        unit = m.group(2).lower()
                        extracted_units[int(idx)] = (num, unit)
                        unit_counter[unit] = unit_counter.get(unit, 0) + 1

                # If multiple distinct units were recognized
                if len(unit_counter) > 1:
                    for group in unit_groups:
                        present = set(unit_counter.keys()).intersection(group["units"].keys())
                        if len(present) > 1:
                            target_unit = group["target"]
                            non_target_indices = [
                                idx
                                for idx, (_, u) in extracted_units.items()
                                if u != target_unit and u in group["units"]
                            ]

                            sample_vals = [
                                str(series.loc[idx]) for idx in non_target_indices[:10]
                            ]

                            issue = Issue(
                                issue_id=f"unit_{col}_{uuid.uuid4().hex[:6]}",
                                issue_type=IssueType.UNIT_MISMATCH,
                                severity=Severity.HIGH,
                                column=col,
                                row_indices=non_target_indices,
                                description=f"Column '{col}' contains mixed measurement units: {list(unit_counter.keys())}.",
                                current_values=sample_vals,
                                suggested_fix=f"Normalize all values to standard unit '{target_unit}'.",
                                fix_function="_fix_unit_mismatches",
                                metadata={
                                    "target_unit": target_unit,
                                    "unit_conversions": group["units"],
                                    "mode": "string_suffix",
                                },
                            )
                            issues.append(issue)
                            break

            # Case B: Numeric column with bimodal magnitude clustering (e.g. kg vs lbs ratio ~2.2)
            elif pd.api.types.is_numeric_dtype(series):
                clean_num = pd.to_numeric(series, errors="coerce").dropna()
                if len(clean_num) >= 20 and clean_num.min() > 0:
                    med = float(clean_num.median())
                    lower_half = clean_num[clean_num < med]
                    upper_half = clean_num[clean_num >= med]

                    if len(lower_half) >= 8 and len(upper_half) >= 8:
                        lower_med = float(lower_half.median())
                        upper_med = float(upper_half.median())

                        if lower_med > 0:
                            ratio = upper_med / lower_med
                            # Check lbs to kg ratio (~2.204)
                            if 2.05 <= ratio <= 2.35:
                                affected_indices = [
                                    int(i) for i in upper_half.index.tolist()
                                ]
                                issue = Issue(
                                    issue_id=f"unit_num_{col}_{uuid.uuid4().hex[:6]}",
                                    issue_type=IssueType.UNIT_MISMATCH,
                                    severity=Severity.MEDIUM,
                                    column=col,
                                    row_indices=affected_indices,
                                    description=(
                                        f"Column '{col}' exhibits bimodal clusters (ratio ~{ratio:.2f}), "
                                        "suggesting mixed units (e.g., kg and lbs)."
                                    ),
                                    current_values=[
                                        round(float(v), 2)
                                        for v in upper_half.head(10).tolist()
                                    ],
                                    suggested_fix="Normalize upper cluster by converting lbs to kg (factor 0.453592).",
                                    fix_function="_fix_unit_mismatches",
                                    metadata={
                                        "conversion_factor": 0.453592,
                                        "target_cluster": "upper",
                                        "mode": "bimodal_numeric",
                                    },
                                )
                                issues.append(issue)

        return issues

    def _detect_whitespace_issues(self, df: pd.DataFrame) -> list[Issue]:
        """Detects leading, trailing, and excessive internal whitespace in string columns."""
        issues: list[Issue] = []

        for col in df.columns:
            series = df[col]
            if not (series.dtype == object or pd.api.types.is_string_dtype(series)):
                continue

            non_null = series.dropna().astype(str)
            if non_null.empty:
                continue

            affected_indices: list[int] = []
            sample_vals: list[str] = []

            for idx, val in non_null.items():
                has_outer = val != val.strip()
                has_multi_space = bool(re.search(r"\s{2,}", val))
                has_special_ws = bool(re.search(r"[\r\n\t\xa0]", val))

                if has_outer or has_multi_space or has_special_ws:
                    affected_indices.append(int(idx))
                    if len(sample_vals) < 10:
                        sample_vals.append(repr(val))

            if affected_indices:
                ws_count = len(affected_indices)
                ws_pct = round((ws_count / len(df)) * 100, 2)
                severity = Severity.LOW if ws_pct < 20.0 else Severity.MEDIUM

                issue = Issue(
                    issue_id=f"ws_{col}_{uuid.uuid4().hex[:6]}",
                    issue_type=IssueType.WHITESPACE_ISSUES,
                    severity=severity,
                    column=col,
                    row_indices=affected_indices,
                    description=f"Column '{col}' has {ws_count} row(s) with leading, trailing, or irregular whitespace.",
                    current_values=sample_vals,
                    suggested_fix="Strip edge whitespace and collapse multiple consecutive spaces.",
                    fix_function="_fix_whitespace",
                    metadata={"whitespace_count": ws_count, "whitespace_pct": ws_pct},
                )
                issues.append(issue)

        return issues

    def _detect_type_mismatches(
        self, df: pd.DataFrame, profile: ProfileReport
    ) -> list[Issue]:
        """Detects columns with mixed data types (e.g. predominantly numeric but containing rogue strings)."""
        issues: list[Issue] = []

        for col, col_prof in profile.columns.items():
            if col not in df.columns:
                continue

            series = df[col]
            if series.dtype != object and not pd.api.types.is_string_dtype(series):
                continue

            non_null = series.dropna()
            total_non_null = len(non_null)
            if total_non_null < 5:
                continue

            # Test numeric conversion
            numeric_converted = pd.to_numeric(non_null, errors="coerce")
            numeric_valid_count = int(numeric_converted.notna().sum())
            numeric_ratio = numeric_valid_count / total_non_null

            # Predominantly numeric (>70% but <100%)
            if 0.70 <= numeric_ratio < 1.0:
                mismatch_mask = numeric_converted.isna()
                mismatch_indices = [
                    int(idx) for idx in non_null[mismatch_mask].index.tolist()
                ]

                # Filter out pure sentinel missing values
                real_mismatches: list[int] = []
                for idx in mismatch_indices:
                    raw_val = str(series.loc[idx]).strip().lower()
                    if raw_val not in self.SENTINEL_MISSING_TOKENS:
                        real_mismatches.append(idx)

                if real_mismatches:
                    sample_vals = [
                        repr(str(series.loc[idx])) for idx in real_mismatches[:10]
                    ]
                    issue = Issue(
                        issue_id=f"type_{col}_{uuid.uuid4().hex[:6]}",
                        issue_type=IssueType.TYPE_MISMATCH,
                        severity=Severity.HIGH,
                        column=col,
                        row_indices=real_mismatches,
                        description=(
                            f"Column '{col}' is {numeric_ratio * 100:.1f}% numeric but contains "
                            f"{len(real_mismatches)} non-numeric text value(s)."
                        ),
                        current_values=sample_vals,
                        suggested_fix="Coerce column to numeric, transforming non-numeric entries to NaN.",
                        fix_function="_fix_type_mismatches",
                        metadata={
                            "majority_type": "numeric",
                            "mismatch_count": len(real_mismatches),
                        },
                    )
                    issues.append(issue)

        return issues
