"""Audit logging engine for messy-csv-doctor.

Tracks, serializes, and formats all remediation decisions and transformations
applied to tabular datasets with comprehensive provenance.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .models import AuditEntry, FixResult, Issue, IssueType


class AuditLog:
    """Maintains an auditable trail of all remediation operations and skips."""

    def __init__(self, original_path: str = "") -> None:
        """Initializes the AuditLog.

        Args:
            original_path: Filepath or source identifier for the dataset being processed.
        """
        self.original_path = str(original_path)
        self.entries: list[AuditEntry] = []
        self._severity_map: dict[str, str] = {}

    def log_fix(self, issue: Issue, result: FixResult) -> None:
        """Records a successful fix application.

        Args:
            issue: The Issue object that was addressed.
            result: The FixResult detailing the modifications performed.
        """
        self._severity_map[issue.issue_id] = str(issue.severity.value)

        before_vals = self._normalize_snapshot(result.before_snapshot)
        after_vals = self._normalize_snapshot(result.after_snapshot)

        entry = AuditEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            issue_id=issue.issue_id,
            issue_type=issue.issue_type,
            action="FIXED",
            column=issue.column,
            rows_affected=result.rows_affected,
            description=result.description or issue.description,
            before_values=before_vals,
            after_values=after_vals,
            reason=issue.suggested_fix,
        )
        self.entries.append(entry)

    def log_skip(self, issue: Issue, reason: str) -> None:
        """Records a skipped or rejected issue fix.

        Args:
            issue: The Issue that was skipped.
            reason: Explanation for skipping remediation.
        """
        self._severity_map[issue.issue_id] = str(issue.severity.value)

        entry = AuditEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            issue_id=issue.issue_id,
            issue_type=issue.issue_type,
            action="SKIPPED",
            column=issue.column,
            rows_affected=0,
            description=issue.description,
            before_values=self._normalize_snapshot(issue.current_values),
            after_values=[],
            reason=reason,
        )
        self.entries.append(entry)

    def to_dataframe(self) -> pd.DataFrame:
        """Converts audit entries into a pandas DataFrame.

        Returns:
            A pandas DataFrame representation of all audit entries.
        """
        if not self.entries:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "issue_id",
                    "issue_type",
                    "action",
                    "column",
                    "rows_affected",
                    "description",
                    "reason",
                ]
            )

        records = [
            {
                "timestamp": e.timestamp,
                "issue_id": e.issue_id,
                "issue_type": str(e.issue_type.value if isinstance(e.issue_type, IssueType) else e.issue_type),
                "action": e.action,
                "column": e.column or "",
                "rows_affected": e.rows_affected,
                "description": e.description,
                "reason": e.reason,
            }
            for e in self.entries
        ]
        return pd.DataFrame(records)

    def to_markdown(self) -> str:
        """Renders the audit trail as a formatted GitHub-flavored Markdown table.

        Returns:
            A string containing the markdown audit report.
        """
        if not self.entries:
            return "_No modifications or actions were recorded in this session._"

        lines = [
            "# Remediation Audit Log",
            f"**Target Dataset:** `{self.original_path}`  ",
            f"**Generated:** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`  ",
            "",
            "| Timestamp (UTC) | Action | Issue Type | Column | Rows Affected | Details |",
            "| :--- | :--- | :--- | :--- | :---: | :--- |",
        ]

        for e in self.entries:
            action_badge = e.action if e.action == "FIXED" else f"_{e.action}_"
            type_str = (
                e.issue_type.value
                if isinstance(e.issue_type, IssueType)
                else str(e.issue_type)
            )
            col_str = f"`{e.column}`" if e.column else "_table_"
            details = (e.description or e.reason or "").replace("|", "\\|")

            lines.append(
                f"| {e.timestamp[:19]} | {action_badge} | {type_str} | {col_str} | {e.rows_affected:,} | {details} |"
            )

        return "\n".join(lines)

    def save(self, path: str) -> None:
        """Saves the audit log as a JSON Lines (.jsonl) file.

        Args:
            path: Destination file path.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as f:
            for entry in self.entries:
                data = (
                    entry.model_dump()
                    if hasattr(entry, "model_dump")
                    else entry.dict()
                )
                f.write(json.dumps(data) + "\n")

    @classmethod
    def load(cls, path: str) -> AuditLog:
        """Loads an AuditLog from a JSON Lines (.jsonl) file.

        Args:
            path: Source file path.

        Returns:
            An AuditLog instance populated with saved entries.
        """
        instance = cls(original_path=path)
        in_path = Path(path)
        if not in_path.exists():
            return instance

        with open(in_path, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    data = json.loads(line_str)
                    instance.entries.append(AuditEntry(**data))

        return instance

    def summary(self) -> dict[str, Any]:
        """Calculates high-level statistical summaries of all logged actions.

        Returns:
            A dictionary containing issue counts, action breakdowns, and categorical distributions.
        """
        total = len(self.entries)
        fixed = sum(1 for e in self.entries if e.action == "FIXED")
        skipped = sum(1 for e in self.entries if e.action == "SKIPPED")

        by_type: dict[str, int] = {}
        for e in self.entries:
            t = (
                e.issue_type.value
                if isinstance(e.issue_type, IssueType)
                else str(e.issue_type)
            )
            by_type[t] = by_type.get(t, 0) + 1

        by_severity: dict[str, int] = {}
        for e in self.entries:
            sev = self._severity_map.get(e.issue_id, "unknown")
            by_severity[sev] = by_severity.get(sev, 0) + 1

        return {
            "total_issues": total,
            "fixed": fixed,
            "skipped": skipped,
            "by_type": by_type,
            "by_severity": by_severity,
        }

    @staticmethod
    def _normalize_snapshot(snapshot: Any) -> list[Any]:
        """Normalizes snapshot structures to a list of serializable values."""
        if snapshot is None:
            return []
        if isinstance(snapshot, list):
            return [str(item) for item in snapshot[:10]]
        if isinstance(snapshot, dict):
            return [f"{k}: {v}" for k, v in list(snapshot.items())[:10]]
        return [str(snapshot)]
