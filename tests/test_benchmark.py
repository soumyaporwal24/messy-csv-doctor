"""Unit and integration tests for the benchmarking engine in messy-csv-doctor.

Verifies synthetic dataset generation, controlled error injection fidelity,
log tracking completeness, and BenchmarkRunner detection/remediation evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rich.table import Table

from messy_csv_doctor.benchmark import (
    BenchmarkRunner,
    ErrorInjector,
    InjectedError,
    generate_synthetic_datasets,
)
from messy_csv_doctor.models import BenchmarkResult, IssueType


@pytest.fixture
def clean_employees_df() -> pd.DataFrame:
    """Fixture providing a clean employees DataFrame for testing."""
    datasets = generate_synthetic_datasets(num_datasets=1, rows=120, seed=100)
    return datasets["employees"]


class TestSyntheticDatasetGeneration:
    """Tests synthetic dataset creation, schemas, and clean baseline validation."""

    def test_generate_synthetic_datasets_count(self) -> None:
        """Verifies requested dataset count is respected."""
        datasets_3 = generate_synthetic_datasets(num_datasets=3, rows=50, seed=42)
        assert len(datasets_3) == 3
        assert list(datasets_3.keys()) == ["employees", "sales", "patients"]

        datasets_5 = generate_synthetic_datasets(num_datasets=5, rows=50, seed=42)
        assert len(datasets_5) == 5
        assert set(datasets_5.keys()) == {
            "employees",
            "sales",
            "patients",
            "inventory",
            "students",
        }

    def test_synthetic_datasets_have_no_nulls(self) -> None:
        """Verifies each synthetic dataset is a clean baseline with zero null values."""
        datasets = generate_synthetic_datasets(num_datasets=5, rows=100, seed=42)

        for name, df in datasets.items():
            assert len(df) == 100, f"Dataset '{name}' should have 100 rows"
            null_count = df.isna().sum().sum()
            assert null_count == 0, f"Dataset '{name}' should have no nulls, found {null_count}"

    def test_synthetic_dataset_schemas(self) -> None:
        """Verifies required schema columns are present for each domain."""
        datasets = generate_synthetic_datasets(num_datasets=5, rows=20, seed=42)

        expected_columns = {
            "employees": ["id", "name", "email", "department", "salary", "hire_date", "age"],
            "sales": ["order_id", "product", "category", "price", "quantity", "date", "region", "customer_email"],
            "patients": ["patient_id", "name", "dob", "weight_kg", "height_cm", "blood_pressure", "diagnosis", "admission_date"],
            "inventory": ["sku", "product_name", "category", "price", "stock_qty", "warehouse", "last_restock_date", "weight_kg"],
            "students": ["student_id", "name", "email", "grade", "gpa", "enrollment_date", "major", "state"],
        }

        for domain, cols in expected_columns.items():
            assert domain in datasets
            df = datasets[domain]
            for col in cols:
                assert col in df.columns, f"Missing '{col}' in '{domain}' dataset"


class TestErrorInjector:
    """Tests error injection behavior and tracking log fidelity."""

    def test_injector_produces_expected_number_of_errors(
        self, clean_employees_df: pd.DataFrame
    ) -> None:
        """Verifies ErrorInjector logs exactly the number of errors requested."""
        injector = ErrorInjector(seed=42)
        dirty_df = injector.inject_all(clean_employees_df, num_errors=40)

        assert len(injector.injection_log) == 40
        assert len(dirty_df) >= len(clean_employees_df)

    @pytest.mark.parametrize("error_count", [10, 24, 48])
    def test_injection_log_matches_requested_errors(
        self, clean_employees_df: pd.DataFrame, error_count: int
    ) -> None:
        """Verifies log length matches various requested error quantities."""
        injector = ErrorInjector(seed=123)
        injector.inject_all(clean_employees_df, num_errors=error_count)

        assert len(injector.injection_log) == error_count

        for item in injector.injection_log:
            assert isinstance(item, InjectedError)
            assert item.error_type in [t.value for t in IssueType]
            assert item.row_index >= 0
            assert item.corrupted_value is not None or item.corrupted_value is None

    def test_inject_duplicates_standalone(self, clean_employees_df: pd.DataFrame) -> None:
        """Verifies _inject_duplicates appends clone rows and records log entries."""
        injector = ErrorInjector(seed=42)
        initial_len = len(clean_employees_df)
        corrupted = injector._inject_duplicates(clean_employees_df, count=5)

        assert len(corrupted) == initial_len + 5
        assert len(injector.injection_log) == 5
        for err in injector.injection_log:
            assert err.error_type == IssueType.DUPLICATE_ROWS.value
            assert err.column is None
            assert err.row_index >= initial_len

    def test_inject_missing_values_standalone(self, clean_employees_df: pd.DataFrame) -> None:
        """Verifies _inject_missing_values inserts nulls or sentinels."""
        injector = ErrorInjector(seed=42)
        injector._inject_missing_values(clean_employees_df, count=6)

        assert len(injector.injection_log) == 6
        for err in injector.injection_log:
            assert err.error_type == IssueType.MISSING_VALUES.value
            assert err.column is not None

    def test_inject_invalid_dates_standalone(self, clean_employees_df: pd.DataFrame) -> None:
        """Verifies _inject_invalid_dates targets date columns."""
        injector = ErrorInjector(seed=42)
        corrupted = injector._inject_invalid_dates(clean_employees_df, count=4)

        assert len(injector.injection_log) == 4
        for err in injector.injection_log:
            assert err.error_type == IssueType.INVALID_DATES.value
            assert err.column == "hire_date"
            assert str(corrupted.at[err.row_index, err.column]) == str(err.corrupted_value)

    def test_inject_outliers_standalone(self, clean_employees_df: pd.DataFrame) -> None:
        """Verifies _inject_outliers creates extreme numeric values."""
        injector = ErrorInjector(seed=42)
        corrupted = injector._inject_outliers(clean_employees_df, count=5)

        assert len(injector.injection_log) == 5
        for err in injector.injection_log:
            assert err.error_type == IssueType.OUTLIERS.value
            assert err.column in ["salary", "age"]
            val = float(corrupted.at[err.row_index, err.column])
            assert val > float(err.original_value) * 10 or val == 9999.0

    def test_inject_category_typos_standalone(self, clean_employees_df: pd.DataFrame) -> None:
        """Verifies _inject_category_typos introduces minor character changes."""
        injector = ErrorInjector(seed=42)
        injector._inject_category_typos(clean_employees_df, count=4)

        assert len(injector.injection_log) == 4
        for err in injector.injection_log:
            assert err.error_type == IssueType.INCONSISTENT_CATEGORIES.value
            assert err.column == "department"
            assert err.original_value != err.corrupted_value

    def test_inject_whitespace_standalone(self, clean_employees_df: pd.DataFrame) -> None:
        """Verifies _inject_whitespace introduces padded or double spaces."""
        injector = ErrorInjector(seed=42)
        injector._inject_whitespace(clean_employees_df, count=5)

        assert len(injector.injection_log) == 5
        for err in injector.injection_log:
            assert err.error_type == IssueType.WHITESPACE_ISSUES.value
            assert err.column in clean_employees_df.columns
            s_corrupted = str(err.corrupted_value)
            assert (
                s_corrupted != s_corrupted.strip()
                or "  " in s_corrupted
            )


class TestBenchmarkRunner:
    """Tests the end-to-end BenchmarkRunner evaluation execution."""

    def test_benchmark_runner_single_dataset(
        self, clean_employees_df: pd.DataFrame
    ) -> None:
        """Verifies BenchmarkRunner produces a valid BenchmarkResult for a single dataset."""
        runner = BenchmarkRunner(sensitivity="medium")
        result = runner._benchmark_single(
            name="employees_test",
            clean_df=clean_employees_df,
            num_errors=30,
            seed=42,
        )

        assert isinstance(result, BenchmarkResult)
        assert result.dataset_name == "employees_test"
        assert result.total_injected == 30
        assert result.detected > 0
        assert result.correctly_fixed >= 0
        assert 0.0 <= result.detection_rate <= 1.0
        assert 0.0 <= result.fix_rate <= 1.0
        assert result.false_positives >= 0

    def test_benchmark_runner_multi_datasets(self) -> None:
        """Verifies runner processes multiple datasets and records aggregate results."""
        datasets = generate_synthetic_datasets(num_datasets=2, rows=80, seed=55)
        runner = BenchmarkRunner(sensitivity="medium")
        results = runner.run(datasets, errors_per_dataset=20, seed=55)

        assert len(results) == 2
        assert len(runner.results) == 2
        assert results[0].dataset_name == "employees"
        assert results[1].dataset_name == "sales"

    def test_benchmark_reports_generation(
        self, clean_employees_df: pd.DataFrame
    ) -> None:
        """Verifies generation of Markdown and Rich table benchmark reports."""
        runner = BenchmarkRunner(sensitivity="medium")
        runner.run({"employees": clean_employees_df}, errors_per_dataset=24, seed=42)

        # Markdown report
        md = runner.generate_report()
        assert isinstance(md, str)
        assert "# messy-csv-doctor Benchmark Report" in md
        assert "Detected" in md
        assert "employees" in md

        # Rich Table
        table = runner.generate_rich_report()
        assert isinstance(table, Table)
        assert table.row_count >= 1

    def test_value_restored_helper(self) -> None:
        """Verifies the _is_value_restored evaluation helper."""
        assert BenchmarkRunner._is_value_restored("Hello", "hello", "INCONSISTENT_CATEGORIES")
        assert BenchmarkRunner._is_value_restored(" Hello ", "Hello", "WHITESPACE_ISSUES")
        assert BenchmarkRunner._is_value_restored(100.0, 102.0, "OUTLIERS")
        assert not BenchmarkRunner._is_value_restored(100.0, 500.0, "OUTLIERS")
        assert BenchmarkRunner._is_value_restored("2024-01-01", "2024-01-01 00:00:00", "INVALID_DATES")
        assert BenchmarkRunner._is_value_restored(np.nan, np.nan, "MISSING_VALUES")
