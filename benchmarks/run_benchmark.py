"""Standalone benchmark execution script for messy-csv-doctor.

Loads or generates synthetic baseline datasets, executes controlled error injection,
runs automated profiling, issue detection, and remediation, displays a formatted
Rich table in the terminal, and writes a detailed markdown report to benchmarks/RESULTS.md.

Usage:
    python benchmarks/run_benchmark.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure package src directory is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import pandas as pd
from rich.console import Console
from rich.panel import Panel

from messy_csv_doctor.benchmark import BenchmarkRunner, generate_synthetic_datasets


def load_or_generate_datasets(
    datasets_dir: Path, num_datasets: int = 5, rows_per_dataset: int = 500, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Loads CSV files from datasets_dir or generates synthetic clean datasets.

    Args:
        datasets_dir: Directory containing baseline CSV files.
        num_datasets: Number of synthetic datasets to generate if directory is empty.
        rows_per_dataset: Number of rows per synthetic dataset.
        seed: Random seed for synthetic generation.

    Returns:
        Dictionary mapping dataset names to clean DataFrames.
    """
    datasets_dir.mkdir(parents=True, exist_ok=True)
    csv_files = list(datasets_dir.glob("*.csv"))

    datasets: dict[str, pd.DataFrame] = {}
    if csv_files:
        for csv_path in sorted(csv_files):
            dataset_name = csv_path.stem
            try:
                df = pd.read_csv(csv_path)
                datasets[dataset_name] = df
            except Exception as e:
                print(f"[!] Warning: Failed to load {csv_path}: {e}")

    # Fallback to synthetic generation if no valid CSVs were loaded
    if not datasets:
        print("[*] Generating synthetic baseline datasets...")
        datasets = generate_synthetic_datasets(
            num_datasets=num_datasets, rows=rows_per_dataset, seed=seed
        )
        # Cache generated baselines for repeatability and inspection
        for name, df in datasets.items():
            cache_file = datasets_dir / f"{name}.csv"
            df.to_csv(cache_file, index=False)

    return datasets


def main() -> None:
    """Executes the benchmark evaluation workflow."""
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]messy-csv-doctor[/bold cyan] [bold white]— Benchmark Evaluation Suite[/bold white]\n"
            "[dim]Injecting known defects into clean baselines to evaluate detection & fix rates[/dim]",
            border_style="cyan",
        )
    )

    benchmarks_dir = PROJECT_ROOT / "benchmarks"
    datasets_dir = benchmarks_dir / "datasets"
    results_path = benchmarks_dir / "RESULTS.md"

    # Step 1: Load or synthesize baseline datasets
    with console.status("[bold green]Loading benchmark datasets...", spinner="dots"):
        datasets = load_or_generate_datasets(
            datasets_dir=datasets_dir,
            num_datasets=5,
            rows_per_dataset=500,
            seed=42,
        )

    console.print(f"[+] Loaded [bold]{len(datasets)}[/bold] clean baseline dataset(s): {', '.join(datasets.keys())}")

    # Step 2: Run benchmark runner
    errors_per_dataset = 50
    console.print(
        f"[*] Running detection and remediation benchmark ([bold]{errors_per_dataset}[/bold] injected errors per dataset)..."
    )

    runner = BenchmarkRunner(sensitivity="medium")
    with console.status("[bold yellow]Executing error injection, detection, and remediation passes...", spinner="dots"):
        runner.run(datasets=datasets, errors_per_dataset=errors_per_dataset, seed=42)

    # Step 3: Print Rich table report
    console.print()
    rich_table = runner.generate_rich_report()
    console.print(rich_table)
    console.print()

    # Step 4: Generate and persist Markdown report
    markdown_report = runner.generate_report()
    results_path.write_text(markdown_report, encoding="utf-8")

    # Aggregate metrics
    total_injected = sum(r.total_injected for r in runner.results)
    total_detected = sum(r.detected for r in runner.results)
    total_fixed = sum(r.correctly_fixed for r in runner.results)
    overall_detection_rate = (
        (total_detected / total_injected * 100) if total_injected > 0 else 0.0
    )
    overall_fix_rate = (
        (total_fixed / total_injected * 100) if total_injected > 0 else 0.0
    )

    console.print(
        Panel(
            f"[bold green]Benchmark Completed Successfully![/bold green]\n\n"
            f"• [bold white]Overall Detection Rate:[/bold white] [bold green]{overall_detection_rate:.1f}%[/bold green] ({total_detected}/{total_injected} errors)\n"
            f"• [bold white]Overall Fix Rate:[/bold white] [bold blue]{overall_fix_rate:.1f}%[/bold blue] ({total_fixed}/{total_injected} restored)\n"
            f"• [bold white]Report saved to:[/bold white] [dim]{results_path}[/dim]",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
