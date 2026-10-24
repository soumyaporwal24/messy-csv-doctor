"""Unit tests for the LLMReasoner module."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from messy_csv_doctor.llm_reasoner import LLMReasoner
from messy_csv_doctor.models import (
    ColumnProfile,
    FixResult,
    Issue,
    IssueType,
    ProfileReport,
    Severity,
)


@pytest.fixture
def sample_issue() -> Issue:
    return Issue(
        issue_id="test_issue_001",
        issue_type=IssueType.MISSING_VALUES,
        severity=Severity.HIGH,
        column="salary",
        row_indices=[1, 4, 7],
        description="Missing values detected in salary column",
        current_values=[None, None, None],
        suggested_fix="Impute with median value",
        fix_function="fix_missing_values",
        metadata={"null_pct": 15.0},
    )


@pytest.fixture
def sample_col_profile() -> ColumnProfile:
    return ColumnProfile(
        name="salary",
        dtype="float64",
        null_count=3,
        null_pct=15.0,
        unique_count=17,
        unique_pct=85.0,
        sample_values=[50000.0, 65000.0, 72000.0],
        stats={"min": 35000.0, "max": 120000.0, "mean": 68000.0},
        inferred_type="numeric",
    )


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
            "salary": [50000.0, None, 72000.0, 80000.0, None],
        }
    )


def test_llm_reasoner_init_without_key():
    with patch.dict("os.environ", {}, clear=True):
        reasoner = LLMReasoner(api_key=None)
        assert reasoner.available is False
        assert reasoner.client is None


def test_rule_based_fallback_analysis(sample_issue, sample_col_profile, sample_df):
    reasoner = LLMReasoner(api_key=None)
    result = reasoner.analyze_issue(sample_issue, sample_col_profile, sample_df)

    assert isinstance(result, dict)
    assert "reasoning" in result
    assert result["recommended_action"] in {"fix", "skip", "manual"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert "suggested_fix_detail" in result
    assert "risk_assessment" in result


def test_rule_based_analysis_all_issue_types():
    reasoner = LLMReasoner(api_key=None)
    for itype in IssueType:
        issue = Issue(
            issue_id=f"test_{itype.value}",
            issue_type=itype,
            severity=Severity.MEDIUM,
            column="test_col",
            row_indices=[0, 1],
            description=f"Test issue for {itype.value}",
            current_values=["sample"],
            suggested_fix="Fix it",
        )
        res = reasoner._rule_based_analysis(issue)
        assert res["recommended_action"] in {"fix", "skip", "manual"}
        assert 0.0 <= res["confidence"] <= 1.0
        assert len(res["reasoning"]) > 0


def test_llm_reasoner_with_mock_client(sample_issue, sample_col_profile, sample_df):
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "reasoning": "Salary nulls should be imputed using median to prevent bias.",
                        "recommended_action": "fix",
                        "confidence": 0.95,
                        "suggested_fix_detail": "Compute column median and fillna.",
                        "risk_assessment": "Low risk of skewing summary metrics.",
                    }
                )
            )
        )
    ]

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response

    reasoner = LLMReasoner(api_key="mock-key")
    reasoner.client = mock_client
    reasoner.available = True

    result = reasoner.analyze_issue(sample_issue, sample_col_profile, sample_df)
    assert result["recommended_action"] == "fix"
    assert result["confidence"] == 0.95
    assert "Salary nulls" in result["reasoning"]


def test_explain_fix():
    reasoner = LLMReasoner(api_key=None)
    issue = Issue(
        issue_id="fix_test",
        issue_type=IssueType.WHITESPACE_ISSUES,
        severity=Severity.LOW,
        column="city",
        description="Whitespace detected",
        suggested_fix="Strip whitespace",
    )
    fix_result = FixResult(
        issue_id="fix_test",
        applied=True,
        rows_affected=5,
        description="Stripped leading and trailing whitespace",
    )

    explanation = reasoner.explain_fix(issue, fix_result)
    assert "whitespace_issues" in explanation or "whitespace" in explanation
    assert "5" in explanation


def test_suggest_schema():
    reasoner = LLMReasoner(api_key=None)
    profile = ProfileReport(
        row_count=100,
        column_count=2,
        columns={
            "age": ColumnProfile(
                name="age",
                dtype="int64",
                null_count=0,
                null_pct=0.0,
                unique_count=50,
                unique_pct=50.0,
                stats={"min": 18, "max": 75},
                inferred_type="integer",
            ),
            "name": ColumnProfile(
                name="name",
                dtype="object",
                null_count=2,
                null_pct=2.0,
                unique_count=98,
                unique_pct=98.0,
                inferred_type="string",
            ),
        },
    )

    schema_code = reasoner.suggest_schema(profile)
    assert "DataFrameSchema" in schema_code
    assert "pa.Int64" in schema_code
    assert "pa.String" in schema_code
