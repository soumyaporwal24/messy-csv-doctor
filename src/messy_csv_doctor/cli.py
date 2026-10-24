"""Command-line interface for messy-csv-doctor.

Provides interactive and automated terminal commands to profile, detect,
remediate, benchmark, and generate reproducible data cleaning scripts.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt
from rich.table import Table

from .audit_log import AuditLog
from .benchmark import BenchmarkRunner, generate_synthetic_datasets
from .detectors import IssueDetector
from .fixers import DataFixer
from .llm_reasoner import LLMReasoner
from .models import Issue, IssueType, ProfileReport, Severity
from .profiler import DataProfiler
from .script_generator import ScriptGenerator
from .validators import SchemaValidator

console = Console()

SEVERITY_ORDER: dict[Severity | str, int] = {
    Severity.CRITICAL: 4,
    Severity.HIGH: 3,
    Severity.MEDIUM: 2,
    Severity.LOW: 1,
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
}

SEVERITY_STYLES: dict[Severity | str, str] = {
    Severity.CRITICAL: "[bold white on red] CRITICAL [/bold white on red]",
    Severity.HIGH: "[bold black on dark_orange] HIGH [/bold black on dark_orange]",
    Severity.MEDIUM: "[bold black on yellow] MEDIUM [/bold black on yellow]",
    Severity.LOW: "[bold white on blue] LOW [/bold white on blue]",
    "critical": "[bold white on red] CRITICAL [/bold white on red]",
    "high": "[bold black on dark_orange] HIGH [/bold black on dark_orange]",
    "medium": "[bold black on yellow] MEDIUM [/bold black on yellow]",
    "low": "[bold white on blue] LOW [/bold white on blue]",
}


def _load_csv(file_path: str | Path) -> pd.DataFrame:
    """Loads a CSV file with automatic fallback for various text encodings.

    Args:
        file_path: Path to the target CSV file.

    Returns:
        Loaded pandas DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If file cannot be decoded with standard encodings.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252"]
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except (UnicodeDecodeError, Exception):
            continue

    return pd.read_csv(path, encoding="latin1", low_memory=False)


def _render_header() -> None:
    """Renders the top banner for the messy-csv-doctor CLI."""
    console.print(
        Panel.fit(
            "[bold cyan]🩺 Messy-CSV Doctor[/bold cyan] [bold white]v1.0.0[/bold white]\n"
            "[dim]AI-Powered CSV Quality Inspection, LLM Diagnosis & Remediation[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )


@click.group()
def main() -> None:
    """Messy-CSV Doctor — AI-powered data cleaning agent."""


@main.command()
@click.argument("input_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default=None, help="Output path for cleaned CSV")
@click.option("--auto-fix", is_flag=True, help="Auto-approve all fixes without prompting")
@click.option(
    "--sensitivity",
    type=click.Choice(["low", "medium", "high"], case_sensitive=False),
    default="medium",
    help="Detection sensitivity threshold",
)
@click.option("--llm-model", default="gpt-4o", help="LLM model for reasoning")
@click.option("--no-llm", is_flag=True, help="Disable LLM reasoning, use rule-based only")
@click.option("--script-output", default=None, help="Path to save reproducible script")
@click.option("--audit-log", default=None, help="Path to save audit log")
def clean(
    input_file: str,
    output: str | None,
    auto_fix: bool,
    sensitivity: str,
    llm_model: str,
    no_llm: bool,
    script_output: str | None,
    audit_log: str | None,
) -> None:
    """Clean a CSV file interactively."""
    _render_header()

    in_path = Path(input_file)
    out_path = Path(output) if output else in_path.with_name(f"{in_path.stem}_cleaned.csv")
    script_path = (
        Path(script_output)
        if script_output
        else in_path.with_name(f"{in_path.stem}_clean_script.py")
    )
    audit_path = (
        Path(audit_log)
        if audit_log
        else in_path.with_name(f"{in_path.stem}_audit_log.md")
    )

    # 1. Load CSV with rich progress
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        progress.add_task("[cyan]Loading dataset...", total=None)
        try:
            df = _load_csv(in_path)
            raw_df = df.copy()
        except Exception as exc:
            console.print(f"[bold red]Error loading CSV:[/bold red] {exc}")
            sys.exit(1)

    initial_rows, initial_cols = df.shape
    console.print(
        f"[green]✓[/green] Loaded [bold]{in_path.name}[/bold] "
        f"([cyan]{initial_rows:,}[/cyan] rows, [cyan]{initial_cols}[/cyan] columns)"
    )

    # 2. Profile data, show summary table
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        progress.add_task("[cyan]Profiling dataset structure & semantics...", total=None)
        profiler = DataProfiler()
        report = profiler.profile(df)

    console.print("\n[bold]Data Profile Overview:[/bold]")
    console.print(profiler.summary_table(report))

    # 3. Detect issues, show issue summary
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        progress.add_task("[cyan]Detecting quality defects and anomalies...", total=None)
        detector = IssueDetector(sensitivity=sensitivity)
        issues = detector.detect_all(df, report)

    if not issues:
        console.print(
            Panel(
                "[bold green]✨ Clean Dataset! No data quality issues were detected.[/bold green]",
                border_style="green",
            )
        )
        return

    # Sort issues by severity descending
    issues.sort(
        key=lambda x: SEVERITY_ORDER.get(x.severity, 0),
        reverse=True,
    )

    # Display detected issues summary table
    console.print(f"\n[bold]Detected Issues ({len(issues)} total):[/bold]")
    issues_table = Table(show_header=True, header_style="bold magenta", border_style="dim")
    issues_table.add_column("#", style="dim", width=4)
    issues_table.add_column("Type", style="bold white")
    issues_table.add_column("Severity", justify="center")
    issues_table.add_column("Target", style="cyan")
    issues_table.add_column("Rows", justify="right")
    issues_table.add_column("Description", style="white")

    for i, iss in enumerate(issues, start=1):
        t_str = iss.issue_type.value if isinstance(iss.issue_type, IssueType) else str(iss.issue_type)
        badge = SEVERITY_STYLES.get(iss.severity, f"[{iss.severity}]")
        target_col = iss.column or "[dim]table[/dim]"
        row_cnt = f"{len(iss.row_indices):,}" if iss.row_indices else "-"
        issues_table.add_row(str(i), t_str, badge, target_col, row_cnt, iss.description)

    console.print(issues_table)

    # Initialize Reasoner
    reasoner: LLMReasoner | None = None
    if not no_llm:
        reasoner = LLMReasoner(model=llm_model)
        if not reasoner.available:
            console.print(
                "[dim yellow]Notice: OpenAI API key not found. LLM reasoning running in degraded rule-based mode.[/dim yellow]"
            )
    else:
        console.print("[dim]LLM reasoning disabled via --no-llm flag.[/dim]")

    # Setup fixing environment
    audit = AuditLog(original_path=str(in_path))
    fixer = DataFixer(audit=audit)
    applied_fixes = []
    applied_issues = []

    # 4. Interactive review of each issue
    total_issues = len(issues)
    for idx, issue in enumerate(issues, start=1):
        type_str = (
            issue.issue_type.value
            if isinstance(issue.issue_type, IssueType)
            else str(issue.issue_type)
        )
        sev_badge = SEVERITY_STYLES.get(issue.severity, str(issue.severity))
        target_name = f"Column: [cyan]{issue.column}[/cyan]" if issue.column else "Scope: [cyan]Dataset / Rows[/cyan]"
        rows_str = f"{len(issue.row_indices):,} rows affected" if issue.row_indices else "Entire table affected"

        panel_lines = [
            f"[bold]Issue {idx}/{total_issues}:[/bold] {sev_badge} [bold white]{type_str}[/bold white]",
            f"{target_name} | {rows_str}",
            f"[bold]Description:[/bold] {issue.description}",
        ]

        if issue.current_values:
            sample_preview = ", ".join(repr(v) for v in issue.current_values[:6])
            panel_lines.append(f"[bold]Current Offending Samples:[/bold] {sample_preview}")

        panel_lines.append(f"[bold]Default Suggested Fix:[/bold] {issue.suggested_fix}")

        # Get LLM or Rule-based analysis
        analysis: dict[str, Any] | None = None
        if reasoner:
            col_prof = report.columns.get(issue.column) if issue.column else None
            analysis = reasoner.analyze_issue(issue, col_prof, df)

        if analysis:
            rec_act = analysis.get("recommended_action", "fix").upper()
            act_color = "green" if rec_act == "FIX" else ("yellow" if rec_act == "SKIP" else "red")
            conf_pct = analysis.get("confidence", 0.85) * 100

            panel_lines.append("")
            panel_lines.append(
                f"[bold cyan]LLM Diagnosis:[/bold cyan] Recommended: [{act_color}]{rec_act}[/{act_color}] "
                f"(Confidence: {conf_pct:.0f}%)"
            )
            panel_lines.append(f"  [bold]Reasoning:[/bold] {analysis.get('reasoning')}")
            panel_lines.append(f"  [bold]Remediation Detail:[/bold] {analysis.get('suggested_fix_detail')}")
            panel_lines.append(f"  [bold]Risk Assessment:[/bold] [italic]{analysis.get('risk_assessment')}[/italic]")

        console.print(
            Panel(
                "\n".join(panel_lines),
                title=f"Diagnostic Card [{idx}/{total_issues}]",
                border_style="cyan" if not auto_fix else "dim",
            )
        )

        # Decision prompt
        if auto_fix:
            action = "a"
            console.print("[dim cyan]-> Auto-fix active: applying remediation...[/dim cyan]")
        else:
            prompt_str = (
                "[bold][A][/bold]pply fix  |  "
                "[bold][S][/bold]kip  |  "
                "[bold][M][/bold]odify  |  "
                "[bold][Q][/bold]uit"
            )
            action = Prompt.ask(
                prompt_str,
                choices=["a", "s", "m", "q"],
                default="a",
                show_choices=False,
                console=console,
            ).lower()

        if action == "a":
            df, fix_result = fixer.fix(df, issue, approved=True)
            if fix_result.applied:
                applied_fixes.append(fix_result)
                applied_issues.append(issue)
                console.print(
                    f"[bold green]✓ Applied:[/bold green] {fix_result.description} "
                    f"([cyan]{fix_result.rows_affected:,}[/cyan] rows modified)"
                )
                if reasoner:
                    explanation = reasoner.explain_fix(issue, fix_result)
                    console.print(f"[dim]{explanation}[/dim]\n")
            else:
                console.print(f"[yellow]! Skipped or could not apply: {fix_result.description}[/yellow]\n")

        elif action == "s":
            df, fix_result = fixer.fix(df, issue, approved=False)
            console.print("[dim]Issue skipped by user.[/dim]\n")

        elif action == "m":
            custom_instruction = Prompt.ask(
                "Enter custom remediation instruction or strategy",
                default=issue.suggested_fix,
                console=console,
            )
            issue.metadata["custom_instruction"] = custom_instruction
            issue.suggested_fix = custom_instruction
            df, fix_result = fixer.fix(df, issue, approved=True)
            if fix_result.applied:
                applied_fixes.append(fix_result)
                applied_issues.append(issue)
                console.print(
                    f"[bold green]✓ Custom Fix Applied:[/bold green] {fix_result.description}\n"
                )

        elif action == "q":
            console.print("[bold yellow]Quitting interactive review. Finalizing applied fixes...[/bold yellow]\n")
            break

    # 5. Validate cleaned data
    console.print("\n[bold]Validating remediated dataset...[/bold]")
    validator = SchemaValidator()
    val_report = validator.validate_cleaned(
        original_df=raw_df,
        cleaned_df=df,
        issues_fixed=applied_fixes,
    )

    if val_report.passed:
        console.print("[bold green]✓ Schema and integrity validation passed! No regressions detected.[/bold green]")
    else:
        console.print("[bold yellow]⚠ Post-cleaning validation notices:[/bold yellow]")
        for warn in val_report.warnings:
            console.print(f"  [yellow]• {warn}[/yellow]")

    # 6. Save cleaned CSV, script, audit log
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    console.print(f"[bold green]✓ Cleaned CSV saved to:[/bold green] {out_path.resolve()}")

    script_gen = ScriptGenerator()
    script_content = script_gen.generate(
        fixes=applied_fixes,
        issues=applied_issues,
        original_path=str(in_path),
        output_path=str(out_path),
    )
    script_gen.save(script_content, str(script_path))
    console.print(f"[bold green]✓ Reproducible Python script saved to:[/bold green] {script_path.resolve()}")

    if str(audit_path).endswith(".md"):
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with open(audit_path, "w", encoding="utf-8") as f:
            f.write(audit.to_markdown())
    else:
        audit.save(str(audit_path))
    console.print(f"[bold green]✓ Audit log saved to:[/bold green] {audit_path.resolve()}")

    # 7. Show final summary
    final_rows, final_cols = df.shape
    summary = audit.summary()

    summary_panel = Panel(
        f"[bold]Remediation Execution Complete[/bold]\n\n"
        f"• Original Shape:  [cyan]{initial_rows:,}[/cyan] rows, [cyan]{initial_cols}[/cyan] columns\n"
        f"• Final Shape:     [cyan]{final_rows:,}[/cyan] rows, [cyan]{final_cols}[/cyan] columns\n"
        f"• Net Row Delta:   [cyan]{final_rows - initial_rows:,}[/cyan] rows\n"
        f"• Total Issues:    [cyan]{total_issues}[/cyan] identified\n"
        f"• Remediated:      [bold green]{summary.get('fixed', 0)}[/bold green] issues\n"
        f"• Skipped:         [dim]{summary.get('skipped', 0)}[/dim] issues\n"
        f"• Total Modified:  [cyan]{sum(f.rows_affected for f in applied_fixes):,}[/cyan] rows altered",
        title="Final Session Summary",
        border_style="green",
    )
    console.print(summary_panel)


@main.command()
@click.argument("input_file", type=click.Path(exists=True, dir_okay=False))
def profile(input_file: str) -> None:
    """Profile a CSV file without cleaning."""
    _render_header()
    in_path = Path(input_file)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        progress.add_task(f"[cyan]Profiling {in_path.name}...", total=None)
        df = _load_csv(in_path)
        profiler = DataProfiler()
        report = profiler.profile(df)

    console.print(f"\n[bold]Dataset Profile:[/bold] [cyan]{in_path.name}[/cyan]")
    console.print(profiler.summary_table(report))

    # Detailed column breakdown table
    col_table = Table(
        title="Column Semantic & Statistical Breakdown",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
    )
    col_table.add_column("Column", style="bold white")
    col_table.add_column("Inferred Type", style="green")
    col_table.add_column("Dtype", style="dim")
    col_table.add_column("Nulls %", justify="right")
    col_table.add_column("Unique %", justify="right")
    col_table.add_column("Key Statistics / Samples", style="white")

    for name, col in report.columns.items():
        null_style = "[red]" if col.null_pct > 10.0 else "[white]"
        null_str = f"{null_style}{col.null_pct:.1f}% ({col.null_count:,})[/]"
        uniq_str = f"{col.unique_pct:.1f}% ({col.unique_count:,})"

        stats_summary = []
        if "mean" in col.stats:
            stats_summary.append(f"mean: {col.stats['mean']:.2f}")
        if "min" in col.stats and "max" in col.stats:
            stats_summary.append(f"range: [{col.stats['min']} .. {col.stats['max']}]")
        if not stats_summary and col.sample_values:
            stats_summary.append(f"samples: {col.sample_values[:3]}")

        col_table.add_row(
            name,
            col.inferred_type,
            col.dtype,
            null_str,
            uniq_str,
            ", ".join(stats_summary) if stats_summary else "-",
        )

    console.print(col_table)


@main.command()
@click.option("--datasets-dir", default=None, help="Directory with clean CSV datasets")
@click.option("--num-datasets", default=5, help="Number of synthetic datasets to generate")
@click.option("--errors-per-dataset", default=50, help="Number of errors to inject per dataset")
def benchmark(
    datasets_dir: str | None,
    num_datasets: int,
    errors_per_dataset: int,
) -> None:
    """Run benchmark: inject errors into clean datasets, measure detection rate."""
    _render_header()
    console.print("[bold]Initializing Benchmark Suite...[/bold]\n")

    datasets: dict[str, pd.DataFrame] = {}

    if datasets_dir:
        dpath = Path(datasets_dir)
        if not dpath.is_dir():
            console.print(f"[bold red]Datasets directory not found:[/bold red] {dpath}")
            sys.exit(1)

        csv_files = list(dpath.glob("*.csv"))
        if not csv_files:
            console.print(f"[bold yellow]No CSV files found in {dpath}. Using synthetic datasets.[/bold yellow]")
            datasets = generate_synthetic_datasets(num_datasets=num_datasets)
        else:
            for f in csv_files[:num_datasets]:
                try:
                    datasets[f.stem] = _load_csv(f)
                except Exception as exc:
                    console.print(f"[dim yellow]Could not load {f.name}: {exc}[/dim yellow]")

    if not datasets:
        console.print(f"[cyan]Synthesizing {num_datasets} realistic domain baseline datasets...[/cyan]")
        datasets = generate_synthetic_datasets(num_datasets=num_datasets)

    console.print(
        f"Running injection benchmark on [bold]{len(datasets)}[/bold] datasets "
        f"([cyan]{errors_per_dataset}[/cyan] injected defects each)...\n"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        progress.add_task("[cyan]Injecting anomalies and evaluating detection/remediation rates...", total=None)
        runner = BenchmarkRunner()
        results = runner.run(
            datasets=datasets,
            errors_per_dataset=errors_per_dataset,
        )

    # Render Rich Table
    console.print(runner.generate_rich_report())

    # Summary averages
    total_inj = sum(r.total_injected for r in results)
    total_det = sum(r.detected for r in results)
    total_fix = sum(r.correctly_fixed for r in results)
    avg_det = (total_det / max(total_inj, 1)) * 100
    avg_fix = (total_fix / max(total_inj, 1)) * 100

    console.print(
        Panel(
            f"[bold]Benchmark Summary:[/bold]\n"
            f"• Total Injected Defects: [cyan]{total_inj:,}[/cyan]\n"
            f"• Total Identified:      [green]{total_det:,}[/green] ([bold green]{avg_det:.1f}%[/bold green])\n"
            f"• Successfully Fixed:    [blue]{total_fix:,}[/blue] ([bold blue]{avg_fix:.1f}%[/bold blue])\n"
            f"• Overall Quality:       "
            f"{'[bold green]PASSED[/bold green]' if avg_det >= 80.0 else '[bold yellow]REVIEW NEEDED[/bold yellow]'}",
            title="Benchmark Evaluation Complete",
            border_style="green" if avg_det >= 80.0 else "yellow",
        )
    )


@main.command()
def version() -> None:
    """Show version."""
    click.echo("messy-csv-doctor v1.0.0")


if __name__ == "__main__":
    main()
