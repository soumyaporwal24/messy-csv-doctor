"""Reproducible script generator for messy-csv-doctor.

Renders standalone, fully reproducible Python cleaning scripts from applied fix operations
using Jinja2 templating.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Template

from .models import FixResult, Issue, IssueType

SCRIPT_TEMPLATE = '''#!/usr/bin/env python3
"""Auto-generated cleaning script by Messy-CSV Doctor.

Original file: {{ original_path }}
Generated: {{ timestamp }}
Fixes applied: {{ fix_functions|length }}
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd


def load_data(file_path: str | Path) -> pd.DataFrame:
    """Load data from CSV file with automatic encoding fallback.

    Args:
        file_path: Path to the target CSV file.

    Returns:
        Loaded pandas DataFrame.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252"]
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except (UnicodeDecodeError, Exception):
            continue

    # Final attempt with standard fallback
    return pd.read_csv(path, encoding="latin1", low_memory=False)


{% for fix in fix_functions %}
def {{ fix.func_name }}(df: pd.DataFrame) -> pd.DataFrame:
    """{{ fix.docstring }}"""
    {% for line in fix.code_lines %}
    {{ line }}
    {% endfor %}
    return df


{% endfor %}
def main(input_path: str, output_path: str) -> None:
    """Execute the data cleaning pipeline."""
    print(f"Loading raw data from: {input_path}")
    df = load_data(input_path)
    initial_rows, initial_cols = df.shape
    print(f"Loaded {initial_rows} rows and {initial_cols} columns\\n")

    print("Applying remediation steps:")
    {% for fix in fix_functions %}
    print(f"  -> Running {{ fix.func_name }}...")
    initial_len = len(df)
    df = {{ fix.func_name }}(df)
    {% endfor %}

    final_rows, final_cols = df.shape
    print("\\nData cleaning pipeline finished successfully:")
    print(f"  Initial shape: ({initial_rows}, {initial_cols})")
    print(f"  Final shape:   ({final_rows}, {final_cols})")
    print(f"  Total row net delta: {final_rows - initial_rows}")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    print(f"Cleaned dataset written to: {out_file.resolve()}")


if __name__ == "__main__":
    in_file = sys.argv[1] if len(sys.argv) > 1 else "{{ original_path }}"
    out_file = sys.argv[2] if len(sys.argv) > 2 else "{{ output_path }}"
    main(in_file, out_file)
'''


class ScriptGenerator:
    """Generates standalone Python scripts replicating interactive cleaning decisions."""

    def __init__(self) -> None:
        """Initializes the ScriptGenerator with the Jinja2 template."""
        self.template = Template(SCRIPT_TEMPLATE)

    def generate(
        self,
        fixes: list[FixResult],
        issues: list[Issue],
        original_path: str,
        output_path: str,
    ) -> str:
        """Generates a standalone Python script reproducing all applied cleaning steps.

        Args:
            fixes: List of FixResult instances detailing operations performed.
            issues: List of Issue instances corresponding to the dataset.
            original_path: Path string of the raw source CSV.
            output_path: Destination path string for the cleaned CSV.

        Returns:
            Rendered Python script content as a string.
        """
        issue_map: dict[str, Issue] = {issue.issue_id: issue for issue in issues}
        applied_fixes = [f for f in fixes if f.applied]

        fix_functions: list[dict[str, Any]] = []

        for idx, fix in enumerate(applied_fixes, start=1):
            issue = issue_map.get(fix.issue_id)
            func_data = self._build_function_spec(idx, fix, issue)
            fix_functions.append(func_data)

        # Normalize paths for Windows/POSIX cross-compatibility in string literals
        norm_orig_path = original_path.replace("\\", "/")
        norm_out_path = output_path.replace("\\", "/")

        timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        rendered = self.template.render(
            original_path=norm_orig_path,
            output_path=norm_out_path,
            timestamp=timestamp_str,
            fix_functions=fix_functions,
        )

        return rendered

    def save(self, script_content: str, path: str) -> None:
        """Writes the generated Python script to disk.

        Args:
            script_content: Generated Python source code.
            path: Target file path to write.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            f.write(script_content)

    def _build_function_spec(
        self,
        index: int,
        fix: FixResult,
        issue: Issue | None,
    ) -> dict[str, Any]:
        """Constructs function metadata and Python transformation code lines for a fix.

        Args:
            index: Positional index of the fix function.
            fix: FixResult instance.
            issue: Matching Issue instance, if found.

        Returns:
            Dictionary with func_name, docstring, and code_lines.
        """
        col = (issue.column if issue and issue.column else "").strip()
        issue_type = issue.issue_type if issue else IssueType.WHITESPACE_ISSUES

        if isinstance(issue_type, IssueType):
            type_str = issue_type.value
        else:
            type_str = str(issue_type)

        safe_type = re.sub(r"[^a-zA-Z0-9]+", "_", type_str).strip("_").lower()
        safe_col = re.sub(r"[^a-zA-Z0-9]+", "_", col).strip("_").lower() if col else "dataset"
        func_name = f"fix_{index:03d}_{safe_type}_{safe_col}".strip("_")

        docstring = (
            f"Fix {type_str} on '{col or 'dataset'}': "
            f"{fix.description or (issue.description if issue else 'Remediation')}."
        )

        code_lines = self._generate_code_lines(fix, issue)

        return {
            "func_name": func_name,
            "docstring": docstring,
            "code_lines": code_lines,
        }

    def _generate_code_lines(self, fix: FixResult, issue: Issue | None) -> list[str]:
        """Synthesizes valid pandas transformation code lines for an issue.

        Args:
            fix: FixResult instance.
            issue: Matching Issue instance.

        Returns:
            List of Python statement strings.
        """
        if issue is None:
            return [
                f"# Generic fix: {fix.description}",
                "pass",
            ]

        # If custom code is provided in metadata, prefer it
        if "script_code" in issue.metadata:
            raw_code = issue.metadata["script_code"]
            if isinstance(raw_code, list):
                return raw_code
            return [line for line in str(raw_code).splitlines() if line.strip()]

        col = issue.column
        meta = issue.metadata

        match issue.issue_type:
            case IssueType.DUPLICATE_ROWS:
                return [
                    "orig_count = len(df)",
                    "df = df.drop_duplicates().reset_index(drop=True)",
                    'print(f"  Removed {orig_count - len(df)} duplicate row(s)")',
                ]

            case IssueType.WHITESPACE_ISSUES:
                if col:
                    return [
                        f'if "{col}" in df.columns:',
                        f'    df["{col}"] = df["{col}"].astype(str).str.strip().str.replace(r"\\s+", " ", regex=True)',
                        f'    df["{col}"] = df["{col}"].replace({{"nan": np.nan, "None": np.nan, "": np.nan}})',
                    ]
                return [
                    "for c in df.select_dtypes(include=['object']).columns:",
                    '    df[c] = df[c].astype(str).str.strip().str.replace(r"\\s+", " ", regex=True)',
                    '    df[c] = df[c].replace({"nan": np.nan, "None": np.nan, "": np.nan})',
                ]

            case IssueType.MISSING_VALUES:
                strategy = meta.get("strategy", "").lower()
                fill_value = meta.get("fill_value")

                if col:
                    if strategy == "drop" or "drop" in (issue.fix_function or ""):
                        return [
                            f'if "{col}" in df.columns:',
                            f'    df = df.dropna(subset=["{col}"]).reset_index(drop=True)',
                        ]
                    if strategy == "mean":
                        return [
                            f'if "{col}" in df.columns:',
                            f'    numeric_series = pd.to_numeric(df["{col}"], errors="coerce")',
                            f'    mean_val = numeric_series.mean()',
                            f'    df["{col}"] = df["{col}"].fillna(mean_val)',
                        ]
                    if strategy == "median":
                        return [
                            f'if "{col}" in df.columns:',
                            f'    numeric_series = pd.to_numeric(df["{col}"], errors="coerce")',
                            f'    median_val = numeric_series.median()',
                            f'    df["{col}"] = df["{col}"].fillna(median_val)',
                        ]
                    if strategy == "mode":
                        return [
                            f'if "{col}" in df.columns and not df["{col}"].mode().empty:',
                            f'    mode_val = df["{col}"].mode().iloc[0]',
                            f'    df["{col}"] = df["{col}"].fillna(mode_val)',
                        ]
                    if fill_value is not None:
                        return [
                            f'if "{col}" in df.columns:',
                            f'    df["{col}"] = df["{col}"].fillna({repr(fill_value)})',
                        ]
                    # Default heuristic fallback
                    return [
                        f'if "{col}" in df.columns:',
                        f'    if pd.api.types.is_numeric_dtype(df["{col}"]):',
                        f'        median_val = pd.to_numeric(df["{col}"], errors="coerce").median()',
                        f'        df["{col}"] = df["{col}"].fillna(median_val)',
                        f'    else:',
                        f'        mode_val = df["{col}"].mode().iloc[0] if not df["{col}"].mode().empty else "Unknown"',
                        f'        df["{col}"] = df["{col}"].fillna(mode_val)',
                    ]
                return [
                    "df = df.dropna().reset_index(drop=True)",
                ]

            case IssueType.INVALID_DATES:
                if col:
                    return [
                        f'if "{col}" in df.columns:',
                        f'    df["{col}"] = pd.to_datetime(df["{col}"], errors="coerce", format="mixed")',
                    ]
                return ["pass"]

            case IssueType.OUTLIERS:
                lower = meta.get("lower_bound")
                upper = meta.get("upper_bound")
                if col and lower is not None and upper is not None:
                    return [
                        f'if "{col}" in df.columns:',
                        f'    df["{col}"] = pd.to_numeric(df["{col}"], errors="coerce")',
                        f'    df["{col}"] = df["{col}"].clip(lower={lower}, upper={upper})',
                    ]
                if issue.row_indices:
                    indices_repr = repr(issue.row_indices[:500])
                    return [
                        f"outlier_indices = {indices_repr}",
                        "df = df.drop(index=[i for i in outlier_indices if i in df.index], errors='ignore').reset_index(drop=True)",
                    ]
                return [
                    f'if "{col}" in df.columns:',
                    f'    numeric_series = pd.to_numeric(df["{col}"], errors="coerce")',
                    f'    q1 = numeric_series.quantile(0.25)',
                    f'    q3 = numeric_series.quantile(0.75)',
                    f'    iqr = q3 - q1',
                    f'    df["{col}"] = numeric_series.clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)',
                ]

            case IssueType.INCONSISTENT_CATEGORIES:
                mapping = meta.get("mapping")
                if col and mapping:
                    return [
                        f'if "{col}" in df.columns:',
                        f"    category_mapping = {repr(mapping)}",
                        f'    df["{col}"] = df["{col}"].astype(str).str.strip().replace(category_mapping)',
                    ]
                if col:
                    return [
                        f'if "{col}" in df.columns:',
                        f'    df["{col}"] = df["{col}"].astype(str).str.strip().str.title()',
                        f'    df["{col}"] = df["{col}"].replace({{"Nan": np.nan, "None": np.nan}})',
                    ]
                return ["pass"]

            case IssueType.UNIT_MISMATCH:
                if col:
                    return [
                        f'if "{col}" in df.columns:',
                        f'    extracted = df["{col}"].astype(str).str.extract(r"([-+]?\\d*\\.?\\d+)")[0]',
                        f'    df["{col}"] = pd.to_numeric(extracted, errors="coerce")',
                    ]
                return ["pass"]

            case IssueType.TYPE_MISMATCH:
                target_type = meta.get("target_type", "numeric")
                if col:
                    if target_type in {"numeric", "float", "int"}:
                        return [
                            f'if "{col}" in df.columns:',
                            f'    df["{col}"] = pd.to_numeric(df["{col}"], errors="coerce")',
                        ]
                    if target_type in {"datetime", "date"}:
                        return [
                            f'if "{col}" in df.columns:',
                            f'    df["{col}"] = pd.to_datetime(df["{col}"], errors="coerce")',
                        ]
                    return [
                        f'if "{col}" in df.columns:',
                        f'    df["{col}"] = df["{col}"].astype(str)',
                    ]
                return ["pass"]

            case IssueType.INVALID_FORMAT:
                clean_regex = meta.get("clean_regex")
                if col and clean_regex:
                    return [
                        f'if "{col}" in df.columns:',
                        f'    df["{col}"] = df["{col}"].astype(str).str.replace(r"{clean_regex}", "", regex=True)',
                    ]
                if col:
                    return [
                        f'if "{col}" in df.columns:',
                        f'    df["{col}"] = df["{col}"].astype(str).str.strip()',
                    ]
                return ["pass"]

            case _:
                return [
                    f"# Custom remediation for {type_str}",
                    "pass",
                ]


__all__ = ["ScriptGenerator"]
