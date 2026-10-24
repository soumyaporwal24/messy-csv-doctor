"""Unit tests for the ScriptGenerator module."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from messy_csv_doctor.models import FixResult, Issue, IssueType, Severity
from messy_csv_doctor.script_generator import ScriptGenerator


def test_script_generator_basic():
    generator = ScriptGenerator()

    issues = [
        Issue(
            issue_id="issue_001",
            issue_type=IssueType.DUPLICATE_ROWS,
            severity=Severity.HIGH,
            description="Found 2 duplicate rows",
            suggested_fix="Drop duplicate rows",
        ),
        Issue(
            issue_id="issue_002",
            issue_type=IssueType.WHITESPACE_ISSUES,
            severity=Severity.LOW,
            column="city",
            description="Trailing spaces in city",
            suggested_fix="Strip whitespace",
        ),
    ]

    fixes = [
        FixResult(
            issue_id="issue_001",
            applied=True,
            rows_affected=2,
            description="Removed 2 duplicate rows",
        ),
        FixResult(
            issue_id="issue_002",
            applied=True,
            rows_affected=5,
            description="Stripped whitespace in column 'city'",
        ),
        FixResult(
            issue_id="issue_003",
            applied=False,
            rows_affected=0,
            description="Skipped",
        ),
    ]

    script = generator.generate(
        fixes=fixes,
        issues=issues,
        original_path="raw_data.csv",
        output_path="cleaned_data.csv",
    )

    assert "def fix_001_duplicate_rows" in script
    assert "def fix_002_whitespace_issues_city" in script
    assert "raw_data.csv" in script
    assert "cleaned_data.csv" in script
    assert "def main(" in script
    # issue_003 was not applied, should not appear as a fix function
    assert "fix_003" not in script


def test_script_generator_save(tmp_path):
    generator = ScriptGenerator()
    script_content = "# Test content"
    out_file = tmp_path / "subdir" / "test_script.py"

    generator.save(script_content, str(out_file))
    assert out_file.is_file()
    assert out_file.read_text(encoding="utf-8") == script_content


def test_script_execution_end_to_end(tmp_path):
    # Create raw CSV
    df = pd.DataFrame(
        {
            "id": [1, 2, 2, 3],
            "city": [" New York ", "Boston", "Boston", " Chicago  "],
        }
    )
    raw_csv = tmp_path / "test_raw.csv"
    clean_csv = tmp_path / "test_clean.csv"
    df.to_csv(raw_csv, index=False)

    issues = [
        Issue(
            issue_id="iss_dup",
            issue_type=IssueType.DUPLICATE_ROWS,
            severity=Severity.HIGH,
            description="Duplicate rows",
            suggested_fix="Drop duplicates",
        ),
        Issue(
            issue_id="iss_ws",
            issue_type=IssueType.WHITESPACE_ISSUES,
            severity=Severity.LOW,
            column="city",
            description="Whitespace in city",
            suggested_fix="Strip whitespace",
        ),
    ]
    fixes = [
        FixResult(issue_id="iss_dup", applied=True, rows_affected=1, description="Deduplicated"),
        FixResult(issue_id="iss_ws", applied=True, rows_affected=2, description="Stripped whitespace"),
    ]

    generator = ScriptGenerator()
    script_code = generator.generate(
        fixes=fixes,
        issues=issues,
        original_path=str(raw_csv),
        output_path=str(clean_csv),
    )

    script_path = tmp_path / "clean_script.py"
    generator.save(script_code, str(script_path))

    # Execute generated script in an isolated namespace
    namespace: dict = {}
    exec(script_code, namespace)
    assert "main" in namespace

    # Run main function from generated script
    namespace["main"](str(raw_csv), str(clean_csv))

    assert clean_csv.is_file()
    cleaned_df = pd.read_csv(clean_csv)
    assert len(cleaned_df) == 3
    assert cleaned_df["city"].tolist() == ["New York", "Boston", "Chicago"]
