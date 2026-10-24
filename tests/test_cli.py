"""Unit and integration tests for the Click CLI."""

from __future__ import annotations

from pathlib import Path
from click.testing import CliRunner
import pandas as pd
import pytest

from messy_csv_doctor.cli import main


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def messy_csv_file(tmp_path: Path) -> Path:
    df = pd.DataFrame(
        {
            "id": [1, 2, 2, 3, 4],
            "name": [" Alice ", "Bob", "Bob", "Charlie", None],
            "age": [25, 30, 30, 250, 22],
            "salary": ["$50,000", "$60,000", "$60,000", "$75,000", "$80,000"],
            "date": ["2023-01-15", "2023/02/20", "2023/02/20", "invalid_date", "2023-05-12"],
        }
    )
    csv_path = tmp_path / "messy_sample.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def test_cli_version(runner: CliRunner):
    result = runner.invoke(main, ["version"])
    assert result.exit_code == 0
    assert "messy-csv-doctor v1.0.0" in result.output


def test_cli_profile(runner: CliRunner, messy_csv_file: Path):
    result = runner.invoke(main, ["profile", str(messy_csv_file)])
    assert result.exit_code == 0
    assert "Dataset Profile" in result.output
    assert "Column Semantic & Statistical Breakdown" in result.output


def test_cli_clean_auto_fix_no_llm(runner: CliRunner, messy_csv_file: Path, tmp_path: Path):
    out_csv = tmp_path / "cleaned.csv"
    script_out = tmp_path / "reproduce.py"
    audit_out = tmp_path / "audit.md"

    result = runner.invoke(
        main,
        [
            "clean",
            str(messy_csv_file),
            "--auto-fix",
            "--no-llm",
            "-o",
            str(out_csv),
            "--script-output",
            str(script_out),
            "--audit-log",
            str(audit_out),
        ],
    )

    assert result.exit_code == 0
    assert out_csv.is_file()
    assert script_out.is_file()
    assert audit_out.is_file()

    # Check cleaned CSV can be read
    cleaned_df = pd.read_csv(out_csv)
    assert len(cleaned_df) <= 5


def test_cli_benchmark_synthetic(runner: CliRunner):
    result = runner.invoke(
        main,
        ["benchmark", "--num-datasets", "1", "--errors-per-dataset", "8"],
    )
    assert result.exit_code == 0
    assert "Benchmark Evaluation Complete" in result.output
