"""Dataset profiler for messy-csv-doctor.

Provides deep statistical analysis and semantic type inference for pandas DataFrames.
Generates comprehensive ProfileReport models and Rich formatted CLI summaries.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from rich.table import Table

from .models import ColumnProfile, ProfileReport


class DataProfiler:
    """Computes comprehensive profiles and semantic statistics for tabular datasets."""

    # Regex patterns for semantic type detection
    _EMAIL_REGEX = re.compile(r"^[\w\.-]+@[\w\.-]+\.[a-zA-Z]{2,}$")
    _PHONE_REGEX = re.compile(
        r"^(\+?\d{1,3}[-.\s]?)?(\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}$"
    )
    _URL_REGEX = re.compile(
        r"^(https?:\/\/)?(www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b([-a-zA-Z0-9()@:%_\+.~#?&//=]*)$"
    )
    _CURRENCY_REGEX = re.compile(
        r"^(\s*[$€£¥₹]\s*-?\d+(?:[.,]\d+)?\s*|\s*-?\d+(?:[.,]\d+)?\s*[$€£¥₹]\s*)$"
    )
    _PERCENTAGE_REGEX = re.compile(r"^\s*-?\d+(?:[.,]\d+)?\s*%\s*$")
    _ZIP_REGEX = re.compile(r"^\d{5}(-\d{4})?$")
    _IPV4_REGEX = re.compile(
        r"^(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$"
    )
    _DATE_PATTERNS = [
        re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$"),
        re.compile(r"^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$"),
    ]

    def profile(self, df: pd.DataFrame) -> ProfileReport:
        """Profiles a DataFrame, generating statistical and semantic metadata for each column.

        Args:
            df: The pandas DataFrame to profile.

        Returns:
            A ProfileReport containing row/column counts, memory metrics, duplicate
            statistics, and detailed ColumnProfile models for every column.
        """
        row_count = len(df)
        column_count = len(df.columns)
        duplicate_count = int(df.duplicated().sum()) if row_count > 0 else 0
        memory_usage_mb = (
            round(float(df.memory_usage(deep=True).sum() / (1024 * 1024)), 3)
            if row_count > 0
            else 0.0
        )

        columns: dict[str, ColumnProfile] = {}
        for col_name in df.columns:
            series = df[col_name]
            col_profile = self._profile_column(series, col_name, row_count)
            columns[col_name] = col_profile

        return ProfileReport(
            row_count=row_count,
            column_count=column_count,
            columns=columns,
            duplicate_count=duplicate_count,
            memory_usage_mb=memory_usage_mb,
            issues_found=0,
        )

    def _profile_column(
        self, series: pd.Series, col_name: str, total_rows: int
    ) -> ColumnProfile:
        """Profiles an individual column.

        Args:
            series: Column pandas Series.
            col_name: Name of the column.
            total_rows: Total rows in the DataFrame.

        Returns:
            ColumnProfile containing summary statistics and inferred type.
        """
        dtype_str = str(series.dtype)
        null_count = int(series.isna().sum())
        null_pct = (
            round(float(null_count / total_rows * 100), 2) if total_rows > 0 else 0.0
        )
        unique_count = int(series.nunique(dropna=True))
        unique_pct = (
            round(float(unique_count / total_rows * 100), 2) if total_rows > 0 else 0.0
        )

        # Sample values
        non_null_series = series.dropna()
        sample_values: list[Any] = []
        if not non_null_series.empty:
            samples = non_null_series.drop_duplicates().head(5).tolist()
            sample_values = [self._to_serializable(val) for val in samples]

        # Inferred type
        inferred_type = self._infer_type(series)

        # Descriptive statistics
        stats: dict[str, Any] = {}
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            stats = self._compute_numeric_stats(non_null_series)
        elif pd.api.types.is_datetime64_any_dtype(series):
            stats = self._compute_datetime_stats(non_null_series)
        elif inferred_type in ("date", "datetime"):
            stats = self._compute_inferred_datetime_stats(non_null_series)
        else:
            stats = self._compute_text_stats(non_null_series)

        return ColumnProfile(
            name=str(col_name),
            dtype=dtype_str,
            null_count=null_count,
            null_pct=null_pct,
            unique_count=unique_count,
            unique_pct=unique_pct,
            sample_values=sample_values,
            stats=stats,
            inferred_type=inferred_type,
        )

    def _infer_type(self, series: pd.Series) -> str:
        """Infers the semantic type of a series using regex patterns and heuristics.

        Args:
            series: Column pandas Series.

        Returns:
            A string identifier representing the semantic type (e.g., 'email', 'phone',
            'date', 'url', 'currency', 'percentage', 'zip_code', 'ip_address',
            'boolean', 'integer', 'float', 'categorical', 'text').
        """
        non_null = series.dropna()
        if non_null.empty:
            return "unknown"

        # Explicit bool dtype or boolean values
        if pd.api.types.is_bool_dtype(series):
            return "boolean"

        # Check if values are boolean-like
        if non_null.dtype == object or pd.api.types.is_numeric_dtype(non_null):
            unique_lower = {
                str(v).strip().lower() for v in non_null.drop_duplicates().head(20)
            }
            if unique_lower.issubset({"true", "false", "t", "f", "1", "0", "yes", "no", "y", "n"}):
                if len(unique_lower) <= 2:
                    return "boolean"

        # Explicit datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"

        # Pure numeric types
        if pd.api.types.is_integer_dtype(series):
            return "integer"
        if pd.api.types.is_float_dtype(series):
            return "float"

        # String inspection on sample of values
        str_sample = [str(x).strip() for x in non_null.head(100) if str(x).strip()]
        if not str_sample:
            return "unknown"

        sample_size = len(str_sample)

        # Check numeric strings
        int_matches = sum(
            1 for s in str_sample if re.match(r"^-?\d+$", s)
        )
        if int_matches / sample_size >= 0.8:
            return "integer"

        float_matches = sum(
            1 for s in str_sample if re.match(r"^-?\d+\.\d+$", s)
        )
        if (int_matches + float_matches) / sample_size >= 0.8:
            return "float"

        # Check dates
        date_pattern_matches = sum(
            1
            for s in str_sample
            if any(p.match(s) for p in self._DATE_PATTERNS)
        )
        if date_pattern_matches / sample_size >= 0.7:
            return "date"

        # Try pandas to_datetime on sample
        try:
            converted = pd.to_datetime(pd.Series(str_sample), errors="coerce")
            if converted.notna().sum() / sample_size >= 0.8:
                return "date"
        except Exception:
            pass

        # Check email
        email_matches = sum(1 for s in str_sample if self._EMAIL_REGEX.match(s))
        if email_matches / sample_size >= 0.7:
            return "email"

        # Check phone
        phone_matches = sum(1 for s in str_sample if self._PHONE_REGEX.match(s))
        if phone_matches / sample_size >= 0.7:
            return "phone"

        # Check URL
        url_matches = sum(1 for s in str_sample if self._URL_REGEX.match(s))
        if url_matches / sample_size >= 0.7:
            return "url"

        # Check currency
        currency_matches = sum(1 for s in str_sample if self._CURRENCY_REGEX.match(s))
        if currency_matches / sample_size >= 0.7:
            return "currency"

        # Check percentage
        pct_matches = sum(1 for s in str_sample if self._PERCENTAGE_REGEX.match(s))
        if pct_matches / sample_size >= 0.7:
            return "percentage"

        # Check zip code
        zip_matches = sum(1 for s in str_sample if self._ZIP_REGEX.match(s))
        if zip_matches / sample_size >= 0.7:
            return "zip_code"

        # Check IP address
        ip_matches = sum(1 for s in str_sample if self._IPV4_REGEX.match(s))
        if ip_matches / sample_size >= 0.7:
            return "ip_address"

        # Categorical check
        unique_cnt = series.nunique(dropna=True)
        if unique_cnt < 50 and (unique_cnt / len(non_null)) < 0.2:
            return "categorical"

        return "text"

    def _compute_numeric_stats(self, series: pd.Series) -> dict[str, Any]:
        """Calculates statistical metrics for numeric columns."""
        if series.empty:
            return {}

        clean_series = pd.to_numeric(series, errors="coerce").dropna()
        if clean_series.empty:
            return {}

        min_val = float(clean_series.min())
        max_val = float(clean_series.max())
        mean_val = float(clean_series.mean())
        median_val = float(clean_series.median())
        std_val = (
            float(clean_series.std(ddof=1)) if len(clean_series) > 1 else 0.0
        )
        if np.isnan(std_val):
            std_val = 0.0

        q1 = float(clean_series.quantile(0.25))
        q3 = float(clean_series.quantile(0.75))
        iqr = float(q3 - q1)

        skewness = 0.0
        if len(clean_series) >= 3 and std_val > 0:
            skew_val = clean_series.skew()
            if not np.isnan(skew_val):
                skewness = round(float(skew_val), 3)

        return {
            "min": round(min_val, 4),
            "max": round(max_val, 4),
            "mean": round(mean_val, 4),
            "median": round(median_val, 4),
            "std": round(std_val, 4),
            "skewness": skewness,
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
        }

    def _compute_text_stats(self, series: pd.Series) -> dict[str, Any]:
        """Calculates metrics for string/text columns."""
        if series.empty:
            return {}

        str_series = series.astype(str)
        lengths = str_series.str.len()
        min_length = int(lengths.min()) if not lengths.empty else 0
        max_length = int(lengths.max()) if not lengths.empty else 0
        avg_length = round(float(lengths.mean()), 2) if not lengths.empty else 0.0

        top_counts = str_series.value_counts().head(5)
        most_common = [
            {"value": str(val), "count": int(count)}
            for val, count in top_counts.items()
        ]

        return {
            "min_length": min_length,
            "max_length": max_length,
            "avg_length": avg_length,
            "most_common": most_common,
        }

    def _compute_datetime_stats(self, series: pd.Series) -> dict[str, Any]:
        """Calculates metrics for explicit datetime columns."""
        if series.empty:
            return {}

        min_dt = series.min()
        max_dt = series.max()
        return {
            "min_date": str(min_dt),
            "max_date": str(max_dt),
            "date_range": str(max_dt - min_dt) if pd.notna(min_dt) and pd.notna(max_dt) else "0 days",
        }

    def _compute_inferred_datetime_stats(self, series: pd.Series) -> dict[str, Any]:
        """Calculates metrics for inferred date columns by temporary parsing."""
        parsed = pd.to_datetime(series, errors="coerce").dropna()
        if parsed.empty:
            return self._compute_text_stats(series)

        min_dt = parsed.min()
        max_dt = parsed.max()
        return {
            "min_date": str(min_dt),
            "max_date": str(max_dt),
            "date_range": str(max_dt - min_dt) if pd.notna(min_dt) and pd.notna(max_dt) else "0 days",
        }

    @staticmethod
    def _to_serializable(val: Any) -> Any:
        """Converts numpy and pandas scalars to native Python types."""
        if pd.isna(val):
            return None
        if isinstance(val, (np.integer, np.int64, np.int32)):
            return int(val)
        if isinstance(val, (np.floating, np.float64, np.float32)):
            return float(val)
        if isinstance(val, (np.bool_, bool)):
            return bool(val)
        if isinstance(val, (pd.Timestamp, np.datetime64)):
            return str(val)
        return str(val)

    def summary_table(self, report: ProfileReport) -> Table:
        """Generates a styled Rich Table summarizing the profile report.

        Args:
            report: The ProfileReport to visualize.

        Returns:
            A rich Table displaying column attributes, nulls, uniques, and key stats.
        """
        table = Table(
            title=f"Dataset Profile (Rows: {report.row_count:,} | Columns: {report.column_count} | Duplicates: {report.duplicate_count:,} | Memory: {report.memory_usage_mb:.2f} MB)",
            show_header=True,
            header_style="bold cyan",
            border_style="dim",
        )

        table.add_column("Column", style="bold white")
        table.add_column("Dtype", style="magenta")
        table.add_column("Inferred Type", style="blue")
        table.add_column("Nulls", justify="right")
        table.add_column("Uniques", justify="right")
        table.add_column("Key Stats / Samples", style="dim")

        for col_name, profile in report.columns.items():
            # Color nulls based on severity
            if profile.null_count == 0:
                null_style = "green"
            elif profile.null_pct > 20:
                null_style = "bold red"
            else:
                null_style = "yellow"

            null_str = f"[{null_style}]{profile.null_count:,} ({profile.null_pct:.1f}%)[/{null_style}]"
            unique_str = f"{profile.unique_count:,} ({profile.unique_pct:.1f}%)"

            # Summarize stats or samples
            stats = profile.stats
            if "min" in stats and "max" in stats:
                stats_str = (
                    f"min: {stats['min']} | max: {stats['max']} | "
                    f"mean: {stats.get('mean')} | median: {stats.get('median')}"
                )
            elif "min_date" in stats:
                stats_str = f"range: {stats.get('min_date')} to {stats.get('max_date')}"
            elif "most_common" in stats and stats["most_common"]:
                top_items = [
                    f"{item['value']} ({item['count']})"
                    for item in stats["most_common"][:3]
                ]
                stats_str = f"top: {', '.join(top_items)}"
            else:
                stats_str = f"sample: {', '.join(str(s) for s in profile.sample_values[:3])}"

            table.add_row(
                col_name,
                profile.dtype,
                profile.inferred_type,
                null_str,
                unique_str,
                stats_str,
            )

        return table
