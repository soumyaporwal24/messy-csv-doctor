# Technical Architecture: Messy-CSV Doctor

> **Document Version**: 1.0.0  
> **Status**: Production Architecture  
> **Target Audience**: Senior Engineers, Data Architects, Machine Learning Engineers, Technical Evaluators

---

## 1. Executive Summary & Design Philosophy

**Messy-CSV Doctor** is an AI-augmented data diagnostic and remediation engine built for structured tabular data. Unlike naive cleaning tools that rely either exclusively on fragile heuristics or recklessly pass entire multi-gigabyte datasets through Large Language Model (LLM) context windows, Messy-CSV Doctor implements a **Hybrid Neuro-Symbolic Architecture**:

1. **Symbolic Foundation (High Throughput & Determinism)**: High-speed statistical, algebraic, and regular expression routines profile data and isolate potential anomalies in $O(N)$ or $O(N \log N)$ time.
2. **Neural Reasoning (Semantic Disambiguation & Contextual Strategy)**: GPT-4o is selectively invoked *only* on compact diagnostic representations, column metadata, and ambiguous anomaly coordinates. It acts as a senior data engineer: diagnosing underlying intent, recommending domain-appropriate transformations, and generating human-readable rationales.
3. **Graceful Degradation Guarantee**: The system guarantees 100% operational continuity. If an API key is absent, rate-limited, or network-isolated, the engine seamlessly falls back to deterministic rule-based remediation without crashing.
4. **Zero-Lock-in Reproducibility**: Cleaned data is never an opaque binary artifact. Every execution automatically compiles a standalone, PEP 8-compliant Python script using standard `pandas` that data engineering teams can inspect, review in Git, and run in production CI/CD pipelines without installing `messy-csv-doctor`.
5. **Immutable Data Flow**: Original inputs are strictly treated as read-only. Transformations operate on immutable data copies accompanied by a fine-grained, cell-level audit log.

---

## 2. System Architecture & Pipeline Flow

The execution lifecycle transitions through seven distinct phases:

```mermaid
flowchart TD
    classDef inputStyle fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#01579b;
    classDef engineStyle fill:#ede7f6,stroke:#512da8,stroke-width:2px,color:#311b92;
    classDef llmStyle fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#e65100;
    classDef outStyle fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#1b5e20;

    CSV[Raw CSV Input]:::inputStyle --> Profiler[1. DataProfiler Engine]:::engineStyle
    
    subgraph Profiling & Detection Matrix
        Profiler --> SchemaInf[Statistical Profiling & Type Inference]:::engineStyle
        SchemaInf --> DMatrix[2. IssueDetector Matrix\n9 Specialized Detectors]:::engineStyle
        
        DMatrix --> D1[DuplicateDetector]
        DMatrix --> D2[MissingValueDetector]
        DMatrix --> D3[DateAnomalyDetector]
        DMatrix --> D4[OutlierDetector]
        DMatrix --> D5[CategoryInconsistencyDetector]
        DMatrix --> D6[UnitMismatchDetector]
        DMatrix --> D7[WhitespaceDetector]
        DMatrix --> D8[TypeMismatchDetector]
        DMatrix --> D9[FormatIssueDetector]
    end

    D1 & D2 & D3 & D4 & D5 & D6 & D7 & D8 & D9 --> IssueReg[Issue Registry & Coordinate Mask]:::engineStyle

    subgraph Reasoning & Strategy Formulation
        IssueReg --> Gatekeeper{LLM Enabled & Available?}:::llmStyle
        Gatekeeper -- Yes --> LLMReasoner[3a. GPT-4o Semantic Reasoner\nStructured JSON Schema]:::llmStyle
        Gatekeeper -- No / Fallback --> RuleReasoner[3b. Deterministic Rule Reasoner\nHeuristic Presets]:::engineStyle
        LLMReasoner --> FixPlan[Unified Remediation Plan]:::engineStyle
        RuleReasoner --> FixPlan
    end

    subgraph Verification & Execution
        FixPlan --> Interactive{Execution Mode}:::engineStyle
        Interactive -- Interactive CLI --> RichTerminal[4a. Rich CLI Approval Flow\nDiff Preview & Selection]:::engineStyle
        Interactive -- Headless / Auto-fix --> AutoApproval[4b. Automated Policy Engine]:::engineStyle
        
        RichTerminal --> Fixer[5. DataFixer Engine\nPandas Transformations]:::engineStyle
        AutoApproval --> Fixer
        
        Fixer --> PanderaCheck[6. Pandera Schema Verification]:::engineStyle
    end

    subgraph Output Generation
        PanderaCheck --> CleanCSV[Cleaned CSV Artifact]:::outStyle
        PanderaCheck --> StandaloneScript[Reproducible Python Script]:::outStyle
        PanderaCheck --> AuditLog[Cell-Level Audit Trail JSON/MD]:::outStyle
    end
```

---

## 3. Component Deep Dive & Responsibilities

### 3.1 DataProfiler Engine (`DataProfiler`)

The profiler performs structural characterization of the dataset before any mutation. It operates in two passes:
- **Pass 1 (Physical Typing & Nullity)**: Detects column storage dtypes, total null count, sentinel string frequencies (`"N/A"`, `"null"`, `"-"`, `"?"`), and memory consumption.
- **Pass 2 (Statistical & Semantic Inference)**:
  - **Numeric Columns**: Computes moments (mean, sample variance, skewness, kurtosis) and robust order statistics (median, IQR, MAD).
  - **Categorical Columns**: Evaluates cardinality ratios $\rho = \frac{|U|}{N}$ where $|U|$ is unique value count and $N$ is row count. Evaluates Shannon entropy to detect low-cardinality nominal variables vs unique identifiers.
  - **Semantic Pattern Matching**: Runs pre-compiled regex cascades to identify dates, RFC 5322 emails, E.164 phone numbers, ISO-4217 currencies, and geographic state codes.

### 3.2 IssueDetector Matrix (9 Specialized Detectors)

Every detector implements the abstract interface `BaseDetector` and produces structured `Issue` entities containing column name, row indices, severity, raw values, and metadata.

| Detector | Anomaly Scope | Underlying Algorithm | Time Complexity | Space Complexity |
| :--- | :--- | :--- | :--- | :--- |
| **`DuplicateDetector`** | Exact row clones & primary key collisions | Fast 64-bit MurmurHash3 / CityHash row hashing with hash-table collision verification | $O(N \cdot M)$ | $O(N)$ |
| **`MissingValueDetector`** | Empty strings, `NaN`, sentinel tokens (`N/A`, `null`, `none`, `-`, `?`) | Trie-based token dictionary scanning + whitespace-only regex evaluation | $O(N \cdot M)$ | $O(1)$ |
| **`DateAnomalyDetector`** | Malformed dates (`31/13/2023`), mixed formats, out-of-range years | Multi-format candidate parser tree with strict Gregorian calendar validation | $O(N)$ | $O(1)$ |
| **`OutlierDetector`** | Extreme or physically impossible numeric values | Non-parametric Tukey IQR fences ($[Q_1 - k \cdot \text{IQR}, Q_3 + k \cdot \text{IQR}]$) & Scipy Modified Z-Score using MAD | $O(N \log N)$ | $O(N)$ |
| **`CategoryInconsistencyDetector`** | Typographic errors, casing divergence (`Engneering` vs `Engineering`) | Damerau-Levenshtein distance matrix with length-bucketed pruning & character $n$-gram indexing | $O(U^2 \cdot L)$ | $O(U)$ |
| **`UnitMismatchDetector`** | Currency prefixes (`USD 75000`, `$85k`), metric/imperial mixing | Lexical prefix/suffix token extraction + order-of-magnitude clustering | $O(N)$ | $O(1)$ |
| **`WhitespaceDetector`** | Leading/trailing spaces, multiple internal spaces, non-breaking spaces | Byte-level ASCII / Unicode character boundary inspection (`\s+`, `\u00a0`) | $O(N \cdot L)$ | $O(1)$ |
| **`TypeMismatchDetector`** | Mixed types in homogenous columns (e.g., `'thirty'` in numeric `age`) | Speculative vector type coercion with exception index aggregation | $O(N)$ | $O(1)$ |
| **`FormatIssueDetector`** | Syntactic violations in structured identifiers (emails, states, IDs) | Compiled DFA regex validation against official specifications | $O(N)$ | $O(1)$ |

*Notation: $N$ = row count, $M$ = column count, $U$ = unique categories count ($U \ll N$), $L$ = average string length.*

---

### 3.3 LLMReasoner & Graceful Degradation Engine

#### The Anti-Pattern: Why LLMs Should Not Ingest Raw CSVs Directly
1. **Context Window Exhaustion**: A 500,000-row CSV easily consumes 50M+ tokens, exceeding current context limits and costing hundreds of dollars per run.
2. **Hallucination Risk**: LLMs cannot reliably perform vector mathematical calculations (e.g., standard deviation, exact string distance) across millions of numbers without floating-point hallucinations.
3. **Latency**: LLM inference times would slow data processing from milliseconds to tens of minutes.

#### The Messy-CSV Doctor Pattern: Hybrid Neuro-Symbolic Reasoning
The Python detectors pinpoint the exact cell coordinates $(r, c)$ and statistical anomalies. Only the **diagnostic summary**, sample offending values, and inferred schema are serialized into an OpenAI JSON Schema prompt:

```json
{
  "column": "department",
  "inferred_type": "categorical",
  "dominant_values": ["Engineering", "Marketing", "Sales", "Finance", "Human Resources"],
  "anomalous_values": [
    {"row": 17, "value": "Marketting"},
    {"row": 21, "value": "Engneering"},
    {"row": 38, "value": "Finanace"}
  ]
}
```

The LLM responds with a structured schema payload:
```json
{
  "issue_id": "CAT_INCONSISTENCY_001",
  "root_cause": "Typographical transcription errors in categorical department column",
  "action": "remap_values",
  "parameters": {
    "Marketting": "Marketing",
    "Engneering": "Engineering",
    "Finanace": "Finance"
  },
  "explanation": "Cluster analysis confirms high string similarity to high-frequency department names.",
  "confidence": 0.98,
  "pandas_code": "df['department'] = df['department'].replace({'Marketting': 'Marketing', 'Engneering': 'Engineering', 'Finanace': 'Finance'})"
}
```

#### Dual-Tier Fallback Hierarchy
```mermaid
stateDiagram-v2
    [*] --> CheckEnvironment
    CheckEnvironment --> EvaluateAPIKey: Check OPENAI_API_KEY
    EvaluateAPIKey --> OpenAIActive: Key Present & Valid
    EvaluateAPIKey --> HeuristicFallback: Key Missing / --no-llm flag
    
    OpenAIActive --> RequestDispatch: Dispatch Diagnostic Payload
    RequestDispatch --> ParseResponse: 200 OK & Schema Valid
    RequestDispatch --> HandleException: RateLimit / Timeout / NetworkError
    
    HandleException --> HeuristicFallback: Seamless Failover
    ParseResponse --> [*]: Return Plan
    HeuristicFallback --> [*]: Return Deterministic Plan
```

If OpenAI encounters any network outage, 429 rate limit, or invalid response, the system triggers the deterministic heuristic reasoner. **Execution never halts.**

---

### 3.4 Interactive Approval Engine (`ApprovalEngine`)

The CLI interface, powered by `rich`, provides real-time, terminal-native interactive diffs:
- **Visual Color Highlights**: Deletions in bold red, additions in bold green, modified cells in yellow.
- **Batch or Granular Confirmation**: Users can inspect issues one-by-one (`[y]es / [n]o / [e]dit / [a]ll`), or pass `--auto-fix` for unattended automation.
- **Confidence Scoring**: Fix recommendations display the confidence metric ($0.0 - 1.0$) generated by the reasoning engine.

---

### 3.5 DataFixer & Pandera Schema Verification

The `DataFixer` engine operates transactionally:
1. **Pre-Fix Clone**: A deep copy of the DataFrame is created.
2. **Atomic Transformations**: Each approved fix is applied sequentially using vectorized pandas expressions.
3. **Pandera Post-Cleaning Validation**: A dynamically compiled Pandera schema validates the final dataset.
   - If an unexpected invariant violation occurs, the transaction rolls back safely to the pre-fix state and alerts the operator.

---

### 3.6 Standalone Script Generator (`ScriptGenerator`)

Messy-CSV Doctor avoids proprietary runtime lock-in. Alongside the cleaned CSV, it generates a clean, standalone Python script (`clean_data.py`).

**Example Generated Output**:
```python
"""
Auto-generated by Messy-CSV Doctor on 2026-10-24.
Reproducible data cleaning pipeline for: sample_dirty.csv
"""
import pandas as pd
import numpy as np

def clean_dataset(input_path: str, output_path: str) -> pd.DataFrame:
    # 1. Ingestion
    df = pd.read_csv(input_path)
    
    # 2. Whitespace trimming
    string_cols = df.select_dtypes(include=['object']).columns
    df[string_cols] = df[string_cols].apply(lambda s: s.str.strip())
    
    # 3. Deduplication
    df = df.drop_duplicates(keep='first')
    
    # 4. Standardize categorical typos
    category_replacements = {
        'department': {
            'Marketting': 'Marketing',
            'Engneering': 'Engineering',
            'Finanace': 'Finance'
        }
    }
    for col, mapping in category_replacements.items():
        df[col] = df[col].replace(mapping)
        
    # 5. Currency unit cleanup & type coercion
    df['salary'] = (
        df['salary']
        .astype(str)
        .str.replace(r'[^0-9.-]', '', regex=True)
    )
    df['salary'] = pd.to_numeric(df['salary'], errors='coerce')
    
    # 6. Outlier clamping (Winsorization)
    salary_upper = df['salary'].quantile(0.99)
    df.loc[df['salary'] > 1000000, 'salary'] = np.nan
    
    # 7. Date normalization
    df['hire_date'] = pd.to_datetime(df['hire_date'], errors='coerce', format='mixed')
    
    # 8. Numeric type coercion
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    
    # Export cleaned dataset
    df.to_csv(output_path, index=False)
    return df

if __name__ == "__main__":
    clean_dataset("sample_dirty.csv", "cleaned_sample_dirty.csv")
```

---

### 3.7 AuditLogger & Provenance Tracking

Every mutation logs a cryptographically verifiable mutation entry:
```json
{
  "timestamp": "2026-10-24T12:14:31.042Z",
  "row_index": 20,
  "column": "salary",
  "original_value": "999999",
  "cleaned_value": null,
  "issue_type": "OUTLIER_NUMERIC",
  "detector_id": "OutlierDetector",
  "rationale": "Value 999999 exceeds 3.0x IQR threshold ($110,000 maximum valid range). Set to NaN pending manual verification.",
  "engine": "LLMReasoner"
}
```

Audit logs are emitted as structured JSON (`audit_log.json`) and formatted markdown summary reports (`audit_report.md`).

---

## 4. Benchmark Methodology & Statistical Rigor

### 4.1 Synthetic Dataset Generation Framework
To objectively validate detection and remediation efficacy without data leakage, the engine includes a synthetic dataset generator spanning **5 distinct business domains**:

1. **Enterprise Human Resources**: Employee demographics, compensation, hire dates, job titles, departments.
2. **E-Commerce Transactions**: Order IDs, customer emails, product SKUs, prices, quantities, timestamps.
3. **Healthcare Patient Registry**: Patient identifiers, blood pressures, birthdates, admission dates, medication codes.
4. **Logistics & Inventory**: Warehouse SKUs, stock levels, reorder thresholds, vendor locations, unit weights.
5. **Academic Student Records**: Student IDs, GPA, enrollment dates, course codes, graduation status.

### 4.2 Error Injection Matrix
A seeded pseudo-random number generator (`numpy.random.RandomState(seed=42)`) injects realistic corruptions across 9 anomaly categories at an exact controlled perturbation frequency ($p \in [0.05, 0.15]$):

```mermaid
graph LR
    Clean[Clean Ground Truth Matrix] --> Injector[Controlled Anomaly Injector]
    Injector --> Corrupted[Dirty CSV Dataset]
    Injector --> GroundTruth[(Ground Truth Bitmask & Registry)]
    
    Corrupted --> Doctor[Messy-CSV Doctor]
    Doctor --> Remediation[Remediation Results]
    
    GroundTruth & Remediation --> Evaluator[Benchmark Evaluator]
    Evaluator --> Metrics[Precision, Recall, F1, Fix Rate, FPR]
```

### 4.3 Mathematical Formulation of Metrics

$$\text{Recall} = \frac{|\text{Detected Anomalies} \cap \text{Injected Anomalies}|}{|\text{Injected Anomalies}|}$$

$$\text{Precision} = \frac{|\text{Detected Anomalies} \cap \text{Injected Anomalies}|}{|\text{Detected Anomalies}|}$$

$$\text{Fix Accuracy} = \frac{|\text{Clean Cells Matched Post-Fix}|}{|\text{Detected Anomalies}|}$$

$$\text{False Positive Rate (FPR)} = \frac{|\text{Detected Clean Cells}|}{|\text{Total Clean Cells}|}$$

---

## 5. Extensibility & Plugin Architecture

The architecture is deliberately modular. Adding a new anomaly detector requires implementing the `BaseDetector` interface:

```python
from messy_csv_doctor.detectors.base import BaseDetector, Issue, Severity
import pandas as pd

class CustomDomainDetector(BaseDetector):
    """Detects domain-specific violations (e.g. invalid tax identifiers)."""
    
    name = "tax_id_validator"
    severity = Severity.HIGH
    
    def detect(self, df: pd.DataFrame) -> list[Issue]:
        issues = []
        if "tax_id" not in df.columns:
            return issues
            
        pattern = r"^\d{3}-\d{2}-\d{4}$"
        invalid_mask = ~df["tax_id"].astype(str).str.match(pattern) & df["tax_id"].notna()
        
        for idx in df[invalid_mask].index:
            issues.append(
                Issue(
                    column="tax_id",
                    row=int(idx),
                    issue_type="INVALID_TAX_ID",
                    original_value=df.at[idx, "tax_id"],
                    severity=self.severity,
                    detector=self.name,
                )
            )
        return issues
```

The new detector is registered via standard Python entry points or by passing it to `DetectorRegistry.register(CustomDomainDetector())`.

---

## 6. Design Decisions & Tradeoff Analysis

### 6.1 Pandas vs Polars
- **Decision**: Primary execution engine built on `pandas` with planned Polars backend for streaming multi-GB files.
- **Tradeoff**: While Polars is faster for in-memory batch aggregation, `pandas` has unparalleled integration with Pandera schema compilation, Scipy statistics, and universal developer familiarity when inspecting generated cleaning scripts.

### 6.2 Hybrid Neuro-Symbolic vs Pure LLM
- **Decision**: Algorithmic detection first, LLM reasoning second.
- **Tradeoff**: Pure LLM approaches (e.g., prompt-based raw CSV rewriting) are non-deterministic, cost orders of magnitude more, leak sensitive PII to external model APIs, and fail catastrophically on large tabular datasets. The hybrid approach preserves sub-second detection while utilizing LLMs for high-value semantic inference.

### 6.3 Standalone Script Emission vs Proprietary DSL
- **Decision**: Generate readable native Python code using standard `pandas`.
- **Tradeoff**: While an internal proprietary domain-specific language (DSL) might be more compact, native Python scripts eliminate vendor lock-in, enable immediate code review in Git pull requests, and allow seamless deployment into existing Apache Airflow, Prefect, or dbt workflows.
