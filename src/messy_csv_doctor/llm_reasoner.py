"""LLM reasoning module for messy-csv-doctor.

Provides intelligent diagnostic reasoning, remediation suggestions, schema inference,
and human-readable explanations using OpenAI models (e.g., GPT-4o), with automatic
degraded fallback to deterministic rule-based analysis when LLM access is unavailable.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

import pandas as pd
from openai import APIConnectionError, APIError, OpenAI, RateLimitError

from .models import ColumnProfile, FixResult, Issue, IssueType, ProfileReport, Severity

logger = logging.getLogger(__name__)


class LLMReasoner:
    """LLM-assisted reasoning engine for data quality analysis and remediation."""

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o") -> None:
        """Initializes the LLM reasoner with API credentials and target model.

        Args:
            api_key: Optional OpenAI API key. Defaults to OPENAI_API_KEY environment variable.
            model: OpenAI chat completion model identifier (default: 'gpt-4o').
        """
        self.model = model
        self.available = False
        self.client: OpenAI | None = None

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            # Check for python-dotenv if .env exists
            try:
                from dotenv import load_dotenv

                load_dotenv()
                resolved_key = os.environ.get("OPENAI_API_KEY")
            except ImportError:
                pass

        if resolved_key:
            try:
                self.client = OpenAI(api_key=resolved_key)
                self.available = True
                logger.info("OpenAI LLM Reasoner initialized successfully with model '%s'.", self.model)
            except Exception as e:
                logger.warning("Failed to initialize OpenAI client: %s. Operating in rule-based mode.", e)
                self.available = False
        else:
            logger.info("OpenAI API key not provided. LLM Reasoner operating in degraded rule-based mode.")

    def analyze_issue(
        self,
        issue: Issue,
        column_profile: ColumnProfile | None = None,
        sample_data: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Analyzes an issue to suggest an intelligent fix strategy and risk assessment.

        Args:
            issue: The detected data quality issue to analyze.
            column_profile: Profile metadata of the affected column, if applicable.
            sample_data: Sample DataFrame containing representative rows from the dataset.

        Returns:
            Dictionary containing:
                - 'reasoning' (str): Root cause and necessity of the fix.
                - 'recommended_action' (str): One of 'fix', 'skip', or 'manual'.
                - 'confidence' (float): Confidence score between 0.0 and 1.0.
                - 'suggested_fix_detail' (str): Step-by-step remediation plan.
                - 'risk_assessment' (str): Potential side effects or risks.
        """
        if not self.available or self.client is None:
            return self._rule_based_analysis(issue)

        try:
            messages = self._build_analysis_prompt(issue, column_profile, sample_data)
            response_text = self._call_llm(messages)
            analysis = self._parse_json_response(response_text)

            # Validate expected keys and types
            action = str(analysis.get("recommended_action", "fix")).strip().lower()
            if action not in {"fix", "skip", "manual"}:
                action = "fix"

            confidence = float(analysis.get("confidence", 0.85))
            confidence = max(0.0, min(1.0, confidence))

            return {
                "reasoning": str(analysis.get("reasoning", issue.description)),
                "recommended_action": action,
                "confidence": confidence,
                "suggested_fix_detail": str(
                    analysis.get("suggested_fix_detail", issue.suggested_fix)
                ),
                "risk_assessment": str(
                    analysis.get("risk_assessment", "Standard data cleaning transformation risk.")
                ),
            }
        except Exception as exc:
            logger.warning("LLM analysis failed (%s); falling back to rule-based defaults.", exc)
            return self._rule_based_analysis(issue)

    def explain_fix(self, issue: Issue, fix_result: FixResult) -> str:
        """Generates a human-readable summary explaining what the fix did and why.

        Args:
            issue: The issue that was addressed.
            fix_result: The result model detailing the applied changes.

        Returns:
            A concise, natural-language explanation of the transformation.
        """
        issue_type_str = (
            issue.issue_type.value
            if isinstance(issue.issue_type, IssueType)
            else str(issue.issue_type)
        )
        target = f"column '{issue.column}'" if issue.column else "the dataset"

        if not self.available or self.client is None:
            return (
                f"Resolved {issue_type_str} on {target}. "
                f"{fix_result.description}. "
                f"Modified {fix_result.rows_affected:,} affected row(s)."
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful data engineering assistant. Generate a clear, concise (1-2 sentences) "
                    "explanation describing the data cleaning transformation that was applied and its benefit."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Issue Type: {issue_type_str}\n"
                    f"Target: {target}\n"
                    f"Issue Description: {issue.description}\n"
                    f"Rows Affected: {fix_result.rows_affected}\n"
                    f"Fix Result Description: {fix_result.description}\n"
                    f"Suggested Fix: {issue.suggested_fix}"
                ),
            },
        ]

        try:
            explanation = self._call_llm(messages)
            return explanation.strip()
        except Exception as exc:
            logger.debug("LLM explain_fix failed: %s; using default explanation.", exc)
            return (
                f"Resolved {issue_type_str} on {target}: "
                f"{fix_result.description} ({fix_result.rows_affected:,} row(s) updated)."
            )

    def suggest_schema(self, profile: ProfileReport) -> str:
        """Suggests a Pandera DataFrameSchema definition based on the dataset profile.

        Args:
            profile: The ProfileReport summarizing the dataset's columns and statistics.

        Returns:
            Python source code string declaring a pandera.DataFrameSchema.
        """
        if self.available and self.client is not None:
            try:
                col_summaries: list[dict[str, Any]] = []
                for name, col in profile.columns.items():
                    col_summaries.append(
                        {
                            "name": name,
                            "inferred_type": col.inferred_type,
                            "dtype": col.dtype,
                            "null_pct": col.null_pct,
                            "unique_count": col.unique_count,
                            "stats": col.stats,
                        }
                    )

                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a Pandera schema generation expert. Given dataset column profiles, "
                            "generate a clean, production-ready Python snippet defining a Pandera DataFrameSchema. "
                            "Include sensible Column types and Checks (e.g., Check.greater_than_or_equal_to). "
                            "Return ONLY the executable Python code inside markdown python code blocks."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Dataset Shape: {profile.row_count} rows, {profile.column_count} columns.\n"
                            f"Columns metadata:\n{json.dumps(col_summaries, indent=2, default=str)}"
                        ),
                    },
                ]
                response_text = self._call_llm(messages)
                # Strip markdown code fencing if present
                clean_code = re.sub(r"^```(?:python)?\n", "", response_text.strip())
                clean_code = re.sub(r"\n```$", "", clean_code.strip())
                return clean_code.strip()
            except Exception as exc:
                logger.warning("LLM schema suggestion failed: %s; using deterministic fallback.", exc)

        return self._generate_rule_based_schema(profile)

    def _build_analysis_prompt(
        self,
        issue: Issue,
        column_profile: ColumnProfile | None,
        sample_data: pd.DataFrame | None,
    ) -> list[dict[str, str]]:
        """Constructs the chat prompt messages for diagnosing an issue.

        Args:
            issue: The issue under review.
            column_profile: Optional profile metadata of the column.
            sample_data: Optional sample dataframe.

        Returns:
            List of message dictionaries for the chat completion API.
        """
        system_content = (
            "You are a principal data engineer and data quality expert. "
            "Analyze the given data quality defect, column statistics, and sample rows. "
            "Recommend an optimal fix strategy.\n\n"
            "You must return ONLY a valid JSON object with the following schema:\n"
            "{\n"
            '  "reasoning": "Clear explanation of why this issue occurred and why it must be resolved",\n'
            '  "recommended_action": "fix" | "skip" | "manual",\n'
            '  "confidence": <float between 0.0 and 1.0>,\n'
            '  "suggested_fix_detail": "Concrete step-by-step instructions for remediation",\n'
            '  "risk_assessment": "Assessment of potential data loss or analysis distortion"\n'
            "}"
        )

        issue_type_str = (
            issue.issue_type.value
            if isinstance(issue.issue_type, IssueType)
            else str(issue.issue_type)
        )
        severity_str = (
            issue.severity.value
            if isinstance(issue.severity, Severity)
            else str(issue.severity)
        )

        user_parts = [
            "### Detected Issue Details:",
            f"- Issue ID: {issue.issue_id}",
            f"- Issue Category: {issue_type_str}",
            f"- Severity: {severity_str.upper()}",
            f"- Target Column: {issue.column or 'Entire Dataset'}",
            f"- Affected Row Count: {len(issue.row_indices)}",
            f"- Problem Description: {issue.description}",
            f"- Current Problematic Values Sample: {issue.current_values[:10]}",
            f"- Proposed Remediation: {issue.suggested_fix}",
        ]

        if issue.metadata:
            user_parts.append(f"- Additional Diagnostic Metadata: {json.dumps(issue.metadata, default=str)}")

        if column_profile is not None:
            user_parts.extend(
                [
                    "",
                    "### Column Statistical Profile:",
                    f"- Column Name: {column_profile.name}",
                    f"- Pandas Dtype: {column_profile.dtype}",
                    f"- Inferred Semantic Type: {column_profile.inferred_type}",
                    f"- Missing Values: {column_profile.null_count} ({column_profile.null_pct:.2f}%)",
                    f"- Distinct Values: {column_profile.unique_count} ({column_profile.unique_pct:.2f}%)",
                    f"- Summary Statistics: {json.dumps(column_profile.stats, default=str)}",
                ]
            )

        if sample_data is not None and not sample_data.empty:
            user_parts.extend(
                [
                    "",
                    "### Dataset Sample (First 5 Rows):",
                ]
            )
            try:
                table_md = sample_data.head(5).to_markdown(index=False)
                user_parts.append(str(table_md))
            except Exception:
                user_parts.append(sample_data.head(5).to_string(index=False))

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": "\n".join(user_parts)},
        ]

    def _call_llm(self, messages: list[dict[str, str]], max_retries: int = 3) -> str:
        """Executes a chat completion call with exponential backoff retry logic.

        Args:
            messages: List of message dictionaries.
            max_retries: Maximum number of attempts for transient errors.

        Returns:
            The raw text response from the model.

        Raises:
            RuntimeError: If LLM client is unavailable or all retries are exhausted.
        """
        if self.client is None:
            raise RuntimeError("LLM client is not initialized.")

        last_error: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=0.2,
                )
                content = response.choices[0].message.content
                if content:
                    return content
                raise RuntimeError("Empty response content received from LLM.")
            except (RateLimitError, APIConnectionError) as exc:
                last_error = exc
                wait_time = (2**attempt) * 1.5
                logger.warning(
                    "LLM transient error on attempt %d/%d (%s). Retrying in %.1fs...",
                    attempt + 1,
                    max_retries,
                    exc,
                    wait_time,
                )
                time.sleep(wait_time)
            except APIError as exc:
                logger.error("Non-transient OpenAI API error: %s", exc)
                raise
            except Exception as exc:
                last_error = exc
                logger.warning("Unexpected error during LLM invocation: %s", exc)
                time.sleep(1.0)

        raise RuntimeError(f"Failed to call LLM after {max_retries} attempts: {last_error}")

    def _rule_based_analysis(self, issue: Issue) -> dict[str, Any]:
        """Generates deterministic rule-based analysis and fix recommendations.

        Args:
            issue: The issue to evaluate.

        Returns:
            Structured dictionary with reasoning, recommendation, confidence, and risks.
        """
        col = issue.column or "dataset"

        match issue.issue_type:
            case IssueType.DUPLICATE_ROWS:
                return {
                    "reasoning": (
                        "Duplicate records introduce redundant data that biases aggregate statistics, "
                        "inflates frequency metrics, and compromises downstream machine learning models."
                    ),
                    "recommended_action": "fix",
                    "confidence": 0.98,
                    "suggested_fix_detail": "Deduplicate records by removing subsequent identical rows.",
                    "risk_assessment": (
                        "Low risk. Exact row duplicates are almost always accidental artifacts of ETL or ingestion."
                    ),
                }

            case IssueType.MISSING_VALUES:
                null_pct = issue.metadata.get("null_pct", 0.0)
                if null_pct > 60.0 or issue.severity == Severity.CRITICAL:
                    action = "manual"
                    reasoning = (
                        f"Column '{col}' is missing {null_pct:.1f}% of its values. "
                        "High null volume risks introducing severe synthetic bias if automatically imputed."
                    )
                    fix_detail = "Manually inspect data source or drop column if non-essential."
                    risk = "High risk of skewing distributions or dropping substantial volume of records."
                else:
                    action = "fix"
                    reasoning = (
                        f"Missing values detected in '{col}'. "
                        "Nulls can cause vectorization failures, calculation crashes, and incomplete queries."
                    )
                    fix_detail = (
                        issue.suggested_fix
                        or "Impute missing values using column median/mode or remove null rows."
                    )
                    risk = "Medium risk. Imputing values assumes missingness is at least at random (MAR)."

                return {
                    "reasoning": reasoning,
                    "recommended_action": action,
                    "confidence": 0.88,
                    "suggested_fix_detail": fix_detail,
                    "risk_assessment": risk,
                }

            case IssueType.INVALID_DATES:
                return {
                    "reasoning": (
                        f"Column '{col}' contains inconsistent or malformed date representations, "
                        "preventing chronological ordering, filtering, and time-series feature engineering."
                    ),
                    "recommended_action": "fix",
                    "confidence": 0.92,
                    "suggested_fix_detail": (
                        issue.suggested_fix
                        or "Parse and normalize date values into standard ISO-8601 (YYYY-MM-DD), coercing errors to NaT."
                    ),
                    "risk_assessment": (
                        "Low-to-medium risk. Ambiguous formats (e.g. DD/MM vs MM/DD) might be misconstrued."
                    ),
                }

            case IssueType.OUTLIERS:
                return {
                    "reasoning": (
                        f"Extreme numerical outliers detected in '{col}'. "
                        "These extreme points can severely distort mean, standard deviation, and parametric models."
                    ),
                    "recommended_action": "fix",
                    "confidence": 0.82,
                    "suggested_fix_detail": (
                        issue.suggested_fix
                        or "Winsorize values by clipping at IQR or Z-score thresholds to retain record volume."
                    ),
                    "risk_assessment": (
                        "Medium risk. Extreme outliers might represent valid real-world events or anomalies."
                    ),
                }

            case IssueType.INCONSISTENT_CATEGORIES:
                return {
                    "reasoning": (
                        f"Inconsistent casing, punctuation, or variations in '{col}' "
                        "fragment categorical cardinality and distort group-by operations."
                    ),
                    "recommended_action": "fix",
                    "confidence": 0.94,
                    "suggested_fix_detail": (
                        issue.suggested_fix
                        or "Standardize text casing (e.g. title or lower case) and unify synonymous category labels."
                    ),
                    "risk_assessment": (
                        "Low risk. Categorical normalization maintains semantic identity while unifying aliases."
                    ),
                }

            case IssueType.UNIT_MISMATCH:
                return {
                    "reasoning": (
                        f"Column '{col}' contains conflicting unit notations or embedded unit symbols, "
                        "prohibiting direct numerical computation."
                    ),
                    "recommended_action": "fix",
                    "confidence": 0.89,
                    "suggested_fix_detail": (
                        issue.suggested_fix
                        or "Extract numerical components and convert all measurements to a standardized base unit."
                    ),
                    "risk_assessment": (
                        "Medium risk. Accurate unit conversion factors must match domain context."
                    ),
                }

            case IssueType.TYPE_MISMATCH:
                return {
                    "reasoning": (
                        f"Mixed data types detected in '{col}'. Heterogeneous columns prevent vectorization "
                        "and cause unexpected run-time casting errors."
                    ),
                    "recommended_action": "fix",
                    "confidence": 0.91,
                    "suggested_fix_detail": (
                        issue.suggested_fix
                        or "Cast column values to the dominant data type, coercing invalid entries to null."
                    ),
                    "risk_assessment": (
                        "Medium risk. Uncastable values will be converted to null or default representations."
                    ),
                }

            case IssueType.WHITESPACE_ISSUES:
                return {
                    "reasoning": (
                        f"Extraneous leading, trailing, or repeated whitespace detected in '{col}'. "
                        "Whitespace causes equality comparisons and hash joins to fail silently."
                    ),
                    "recommended_action": "fix",
                    "confidence": 0.99,
                    "suggested_fix_detail": (
                        issue.suggested_fix
                        or "Strip leading/trailing whitespace and collapse internal consecutive spaces."
                    ),
                    "risk_assessment": "Negligible risk. Cosmetic string cleanup with zero semantic data loss.",
                }

            case IssueType.INVALID_FORMAT:
                return {
                    "reasoning": (
                        f"Entries in '{col}' fail to match required structural syntax or regular expression patterns."
                    ),
                    "recommended_action": "fix",
                    "confidence": 0.86,
                    "suggested_fix_detail": (
                        issue.suggested_fix
                        or "Clean extraneous punctuation or standardize string syntax into target format."
                    ),
                    "risk_assessment": (
                        "Medium risk. Malformed strings might be unrecoverable without manual inspection."
                    ),
                }

            case _:
                return {
                    "reasoning": f"Data quality defect identified in {col}: {issue.description}.",
                    "recommended_action": "fix",
                    "confidence": 0.78,
                    "suggested_fix_detail": issue.suggested_fix or "Inspect and apply standard remediation.",
                    "risk_assessment": "Medium risk. Review transformation logic against business constraints.",
                }

    @staticmethod
    def _parse_json_response(raw_text: str) -> dict[str, Any]:
        """Parses a JSON object from raw LLM output, extracting from markdown blocks if needed.

        Args:
            raw_text: Raw string response from LLM.

        Returns:
            Parsed dictionary.
        """
        text = raw_text.strip()
        # Look for markdown code fence
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            text = match.group(1).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Attempt to extract first outer curly bracket block
            brace_match = re.search(r"\{[\s\S]*\}", text)
            if brace_match:
                return json.loads(brace_match.group(0))
            raise

    @staticmethod
    def _generate_rule_based_schema(profile: ProfileReport) -> str:
        """Generates deterministic Python code defining a Pandera DataFrameSchema.

        Args:
            profile: Dataset profiling report.

        Returns:
            Python code string.
        """
        lines = [
            "# Auto-generated Pandera Schema by Messy-CSV Doctor",
            "import pandera as pa",
            "from pandera import Check, Column, DataFrameSchema",
            "",
            "schema = DataFrameSchema(",
            "    columns={",
        ]

        for col_name, col_prof in profile.columns.items():
            pa_type = "pa.String"
            checks: list[str] = []

            inferred = col_prof.inferred_type.lower()
            dtype = col_prof.dtype.lower()

            if "int" in dtype or inferred in {"integer", "id", "count"}:
                pa_type = "pa.Int64"
                min_val = col_prof.stats.get("min")
                if min_val is not None and isinstance(min_val, (int, float)) and min_val >= 0:
                    checks.append(f"Check.greater_than_or_equal_to({min_val})")
            elif "float" in dtype or inferred in {"float", "currency", "percentage", "numeric"}:
                pa_type = "pa.Float64"
            elif "bool" in dtype or inferred == "boolean":
                pa_type = "pa.Bool"
            elif "date" in inferred or "time" in inferred:
                pa_type = "pa.DateTime"
            else:
                pa_type = "pa.String"

            nullable = col_prof.null_pct > 0.0

            lines.append(f"        {repr(col_name)}: Column(")
            lines.append(f"            dtype={pa_type},")
            lines.append(f"            nullable={nullable},")
            if checks:
                checks_str = ", ".join(checks)
                lines.append(f"            checks=[{checks_str}],")
            lines.append("        ),")

        lines.extend(
            [
                "    },",
                "    coerce=True,",
                "    strict=False,",
                ")",
            ]
        )

        return "\n".join(lines)


__all__ = ["LLMReasoner"]
