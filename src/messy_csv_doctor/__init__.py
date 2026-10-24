"""messy-csv-doctor: Automated CSV data quality detection, profiling, and remediation.

An intelligent engine for diagnosing messy CSV datasets, profiling distributions and anomalies,
validating schemas, and applying robust remediations with full auditability.
"""

from .audit_log import AuditLog
from .benchmark import (
    BenchmarkRunner,
    ErrorInjector,
    InjectedError,
    generate_synthetic_datasets,
)
from .detectors import IssueDetector
from .fixers import DataFixer
from .models import (
    AuditEntry,
    BenchmarkResult,
    ColumnProfile,
    FixResult,
    Issue,
    IssueType,
    ProfileReport,
    Severity,
    ValidationReport,
)
from .llm_reasoner import LLMReasoner
from .profiler import DataProfiler
from .script_generator import ScriptGenerator
from .validators import SchemaValidator

__all__ = [
    "DataProfiler",
    "IssueDetector",
    "DataFixer",
    "AuditLog",
    "SchemaValidator",
    "LLMReasoner",
    "ScriptGenerator",
    "BenchmarkRunner",
    "BenchmarkResult",
    "ErrorInjector",
    "InjectedError",
    "generate_synthetic_datasets",
    "IssueType",
    "Severity",
    "Issue",
    "FixResult",
    "ColumnProfile",
    "ProfileReport",
    "AuditEntry",
    "ValidationReport",
]


