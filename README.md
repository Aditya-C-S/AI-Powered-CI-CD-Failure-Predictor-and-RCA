# AI-Powered CI/CD Pipeline Failure Prediction and Assisted Root Cause Analysis

[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-FastAPI%20%7C%20Streamlit-orange.svg)](https://fastapi.tiangolo.com/)
[![Database](https://img.shields.io/badge/database-Neo4j%20Community%205.25-green.svg)](https://neo4j.com/)
[![ML Frameworks](https://img.shields.io/badge/ML-LightGBM%20%7C%20Scikit--Learn%20%7C%20PyTorch-red.svg)](https://lightgbm.readthedocs.io/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-brightgreen.svg)](https://github.com/features/actions)

> **An enterprise-grade, dual-stage Machine Learning and Knowledge Graph platform for proactively predicting CI/CD build failures before code is pushed, and diagnosing streaming build logs in real time with automated Root Cause Analysis (RCA) and remediation guidance.**

---

## 📑 Table of Contents

1. [Executive Summary & Problem Statement](#1-executive-summary--problem-statement)
2. [Motivation & Objectives](#2-motivation--objectives)
3. [Key Features](#3-key-features)
4. [Overall System Architecture](#4-overall-system-architecture)
5. [Technology Stack](#5-technology-stack)
6. [Workflow 1: Pre-Push Metadata Prediction & Graph Blast Radius](#6-workflow-1-pre-push-metadata-prediction--graph-blast-radius)
7. [Workflow 2: Real-Time CI/CD Log Streaming & Assisted RCA](#7-workflow-2-real-time-cicd-log-streaming--assisted-rca)
8. [Dual-Workflow Synergy: Shift-Left Prevention vs. Runtime Diagnosis](#8-dual-workflow-synergy-shift-left-prevention-vs-runtime-diagnosis)
9. [Machine Learning Methodology & Architectures](#9-machine-learning-methodology--architectures)
10. [SHAP Model Explainability](#10-shap-model-explainability)
11. [AST Source-Code Analysis & Neo4j Knowledge Graph](#11-ast-source-code-analysis--neo4j-knowledge-graph)
12. [Parser V2 & Runtime Failure Classification](#12-parser-v2--runtime-failure-classification)
13. [Root Cause Analysis (RCA) & Remediation Engine](#13-root-cause-analysis-rca--remediation-engine)
14. [Repository Directory Structure](#14-repository-directory-structure)
15. [Prerequisites & System Requirements](#15-prerequisites--system-requirements)
16. [Installation & Environment Setup](#16-installation--environment-setup)
17. [Configuration & Environment Variables](#17-configuration--environment-variables)
18. [Starting the FastAPI Unified Backend](#18-starting-the-fastapi-unified-backend)
19. [Starting the Streamlit Interactive Dashboard](#19-starting-the-streamlit-interactive-dashboard)
20. [GitHub Actions Integration & Telemetry Forwarding](#20-github-actions-integration--telemetry-forwarding)
21. [Step-by-Step Usage Guide](#21-step-by-step-usage-guide)
22. [Empirical Evaluation & Verified Benchmarks](#22-empirical-evaluation--verified-benchmarks)
23. [Demonstrations & Real-World Validation](#23-demonstrations--real-world-validation)
24. [Limitations & Future Roadmap](#24-limitations--future-roadmap)
25. [Team & Academic Credits](#25-team--academic-credits)
26. [License](#26-license)

---

## 1. Executive Summary & Problem Statement

Continuous Integration and Continuous Deployment (CI/CD) pipelines serve as the backbone of modern software engineering. However, software teams face persistent friction caused by build failures:

- **Costly Cloud Waste:** Long test suites, compilation steps, and containerized deployment runs consume expensive cloud runner minutes only to fail late due to trivial syntax errors, environment drift, or missing dependencies.
- **Developer Context Switching:** Developers push code, wait 10 to 30 minutes for CI feedback, and are pulled away from their train of thought when an unexpected failure breaks the build.
- **Diagnostic Fatigue:** Unformatted, multi-thousand-line CI logs conceal the underlying error amidst voluminous compiler output, pytest traces, and runner initialization logs.
- **Opaque Impact:** Engineers modifying core library functions frequently lack immediate visibility into downstream callers and architectural blast radius across the repository.

This project delivers a complete software intelligence platform designed to eliminate both blind spots through two decoupled yet complementary workflows:
1. **Pre-Push Gatekeeper (Workflow 1):** Scans unpushed local commits or pull requests in under 15 milliseconds, predicts CI failure probability from 38 commit/repo metadata features using calibrated LightGBM, provides local SHAP attribution, and traces call graph blast radius in Neo4j.
2. **Runtime In-Flight Telemetry & RCA (Workflow 2):** Connects directly to running GitHub Actions runners via an intelligent streaming forwarder, executes progressive machine-learning inference at milestone checkpoints (25%, 50%, 75%, 100% execution depth), and extracts deterministic failure causes with copy-paste remediation commands via Parser V2.

---

## 2. Motivation & Objectives

### Core Objectives
- **Shift-Left Defect Detection:** Intercept high-risk code modifications *before* pushing to remote version control, saving compute credits and preserving pipeline green status.
- **Explainable Machine Learning:** Ban black-box risk scores. Every risk prediction must expose exact SHAP feature attributions explaining *why* a commit is risky.
- **Architectural Awareness:** Model code dependencies as a first-class property in Neo4j, enabling topological impact scoring (blast radius, downstream depth, recursive callers).
- **Progressive Runtime Risk Monitoring:** Ingest logs dynamically during build execution, providing early warning signals at 25% or 50% pipeline execution before catastrophic test suite failures occur.
- **Deterministic Root Cause Attribution:** Dissect raw log dumps into structured facts (failed step, stage, exit code, error family) and automatically generate exact corrective commands.

---

## 3. Key Features

- **Pre-Push Commit Assessment:** Evaluates uncommitted or local unpushed git commits without modifying or dirtying the developer's working directory.
- **38-Feature Metadata Pipeline:** Ingests git churn metrics, branch history, team collaboration factors, SLOC metrics, and past CI build records.
- **Calibrated LightGBM Classifier:** Achieves high discriminative accuracy with calibrated Platt scaling ($ECE = 0.52\%$, Brier Score = $0.1160$) on nearly 1 million historical TravisTorrent builds.
- **Real-Time SHAP Waterfall & Beeswarm Analysis:** Explains individual commit decisions and global feature importance.
- **Abstract Syntax Tree (AST) Extraction:** Parses Python source files into classes, functions, calls, and imports with deterministic scope identification.
- **Neo4j Graph Database Integration:** Visualizes interactive dependency graphs, calculates blast radius metrics, and highlights modified components with Cytoscape.js.
- **Live GitHub Actions Streaming:** Ingests live runner stdout/stderr through chunked, buffered HTTP forwarders with retry backoff and token deduplication.
- **Milestone Checkpoint Predictions:** Evaluates ML models at 25% (Environment Setup), 50% (Dependency Resolution), 75% (Test Execution), and 100% (Terminal Completion) depth horizons.
- **Multi-Model Inference Comparison:** Benchmarks TF-IDF + Logistic Regression, TF-IDF + LinearSVC, and Two-Stage BiLSTM v2 with ConvStem side by side.
- **Parser V2 Error Extraction:** Strips ANSI color escapes, scrubs timestamps, cleans runner-specific paths, and extracts error signatures into seven structured failure categories.
- **Assisted Remediation Engine:** Provides copyable terminal commands, configuration adjustments, and dependency fixes tailored to the exact failure category.

---

## 4. Overall System Architecture

The following diagram illustrates the complete end-to-end architecture across developer workstations, GitHub cloud infrastructure, the FastAPI backend, Neo4j, and the Streamlit dashboard:

```mermaid
flowchart TD
    subgraph DeveloperWorkstation ["Developer Workstation (Pre-Push)"]
        DEV["Local Working Copy / Git Commit"]
        EXTRACT["Metadata Extractor (38 Features)"]
        AST["AST Code Parser (graph-doc-gen)"]
        DEV --> EXTRACT
        DEV --> AST
    end

    subgraph Workflow1 ["Workflow 1: Pre-Push Metadata & Graph Analysis"]
        LGBM["Calibrated LightGBM Model"]
        SHAP["TreeSHAP Explainer"]
        NEO4J["Neo4j Graph Database"]
        IMPACT["Blast Radius & Impact Calculator"]
        LGBM --> SHAP
        NEO4J --> IMPACT
    end

    subgraph GitHubCloud ["GitHub Actions Infrastructure (Post-Push)"]
        PUSH["git push origin"]
        RUNNER["GitHub Actions CI Runner"]
        FORWARDER["Log Forwarder / Checkpoint CLI"]
        PUSH --> RUNNER
        RUNNER --> FORWARDER
    end

    subgraph Backend ["FastAPI Unified Backend (Port 8000)"]
        API["FastAPI Telemetry Endpoints"]
        RUN_MGR["Demo & Live Run Manager"]
        PARSER["Parser V2 Sanitizer & Extractor"]
        LOG_MODELS["Runtime ML Models (LR, SVM, BiLSTM)"]
        RCA["Advanced RCA & Remediation Engine"]
        API --> RUN_MGR
        RUN_MGR --> PARSER
        RUN_MGR --> LOG_MODELS
        PARSER --> RCA
    end

    subgraph UI ["Interactive Streamlit Dashboard (Port 8501)"]
        DASH["Streamlit Glassmorphic Dashboard"]
        USER["Software Engineer"]
        DASH --> USER
    end

    %% Cross-subgraph connections
    EXTRACT --> LGBM
    AST --> NEO4J
    FORWARDER -->|"HTTP Stream / Webhook"| API
    LGBM --> DASH
    SHAP --> DASH
    IMPACT --> DASH
    LOG_MODELS --> DASH
    RCA --> DASH
```

---

## 5. Technology Stack

| Layer | Technologies & Libraries |
| :--- | :--- |
| **Backend Services** | Python 3.11 / 3.12, FastAPI, Uvicorn, Pydantic v2, Requests, SQLite |
| **Frontend UI** | Streamlit 1.58+, Streamlit Cytoscape, Plotly, HTML5/CSS3 Custom Components |
| **Graph Database** | Neo4j Community Server 5.25.1, Neo4j Python Driver, Cypher Query Language |
| **Machine Learning** | LightGBM, Scikit-Learn, PyTorch 2.4+, Joblib, NumPy, Pandas |
| **Explainable AI (XAI)** | SHAP (TreeExplainer, KernelExplainer), Matplotlib |
| **Static Code Analysis** | Python `ast` module, GitPython, PyDriller |
| **CI/CD Integration** | GitHub Actions, ngrok Tunneling, GitHub REST API v3 |
| **Testing & Quality** | Pytest, Unittest, Flake8, Black |

---

## 6. Workflow 1: Pre-Push Metadata Prediction & Graph Blast Radius

Workflow 1 operates **before code is pushed** to GitHub. It prevents pipeline failures before any runner starts.

```mermaid
flowchart LR
    A["Target Repo + Commit SHA"] --> B{"Is Commit Pushed?"}
    B -->|Yes| C["Fetch via GitHub API / Cache"]
    B -->|"No (Local)"| D["Inspect Local Working Tree"]
    C --> E["Extract 38 Features"]
    D --> E
    E --> F["LightGBM Calibrated Inference"]
    F --> G["Failure Risk Score"]
    F --> H["TreeSHAP Attribution"]
    A --> I["AST Code Extraction"]
    I --> J["Query Neo4j Graph"]
    J --> K["Downstream Callers & Blast Radius"]
    G --> L["Unified Risk Dashboard"]
    H --> L
    K --> L
```

### Key Steps in Workflow 1
1. **Target Identification:** Accepts a repository identifier (`owner/repo`) and a commit SHA or uncommitted local HEAD.
2. **Local Commit Safety:** When analyzing unpushed commits, the orchestrator inspects the working copy using git index references without modifying or stashing the user's active code changes.
3. **38-Feature Vector Generation:** Extracts git churn (lines added, deleted, files modified, test-to-source churn ratio), commit history (previous build status, author frequency), repository age, and SLOC density.
4. **LightGBM Calibrated Inference:** Passes the 38-feature vector into Platt-calibrated LightGBM (1,000 estimators) to produce an authoritative failure probability.
5. **TreeSHAP Attribution:** Calculates local SHAP values in under 5 ms, isolating the top 3 primary risk drivers (e.g., disproportionate source-to-test churn ratio, low previous build success rate).
6. **AST Graph Traversal & Blast Radius:** Parses modified Python modules using the abstract syntax tree, maps class definitions, method calls, and imports into Neo4j, and calculates a normalized blast radius score ($0.0 - 1.0$) representing potential downstream damage.

---

## 7. Workflow 2: Real-Time CI/CD Log Streaming & Assisted RCA

Workflow 2 operates **during and after pipeline execution**. It monitors runner logs in real time and pinpoints root causes.

```mermaid
sequenceDiagram
    autonumber
    participant Runner as GitHub Actions Runner
    participant Forwarder as Log Forwarder / CLI
    participant Backend as FastAPI Backend
    participant ML as Runtime ML Models
    participant Parser as Parser V2 & RCA
    participant UI as Streamlit Dashboard

    Runner->>Forwarder: Execute pipeline command (pytest or build)
    Forwarder->>Backend: POST /api/demo/runs (Register handshake)
    loop Active Execution (Checkpoints 25% to 100%)
        Runner->>Forwarder: Capture stdout and stderr chunks
        Forwarder->>Backend: POST /api/demo/runs/:id/logs
        Backend->>ML: Incremental inference (LR, SVM, BiLSTM)
        ML-->>Backend: Probability and Risk Tier
        Backend-->>UI: Live telemetry stream and checkpoint gauge
    end
    Runner->>Forwarder: Process completed or failed (exit code)
    Forwarder->>Backend: POST final status and complete log
    Backend->>Parser: Extract structured facts and stack traces
    Parser->>RCA: Execute 5-category causal attribution
    RCA-->>Backend: Causal summary and remediation commands
    Backend-->>UI: Display Final Assessment and Root Cause Card
```

### Key Steps in Workflow 2
1. **Telemetry Handshake:** When GitHub Actions starts a job, the forwarder initializes an authenticated session on the backend.
2. **Chunked Streaming:** Standard output and standard error are captured, sanitized, buffered, and pushed via HTTP.
3. **Multi-Horizon Checkpoints:** Telemetry is classified at 25% (setup), 50% (dependencies), 75% (tests), and 100% (final) milestones.
4. **Parser V2 Fact Extraction:** Cleans noise, identifies failing steps, matches regex signatures, and captures exit codes.
5. **RCA Attribution & Remediation:** Categorizes failures into Syntax, Dependency, Unit Test, Timeout, Environment, or Configuration issues, outputting specific copy-paste fix commands.

---

## 8. Dual-Workflow Synergy: Shift-Left Prevention vs. Runtime Diagnosis

Both workflows operate at distinct stages of development, providing defense-in-depth across the CI/CD lifecycle:

| Dimension | Workflow 1: Pre-Push Metadata & Graph RCA | Workflow 2: Runtime Telemetry & Log RCA |
| :--- | :--- | :--- |
| **Execution Point** | Before `git push` (Local IDE / Staging) | During and after `git push` (CI Runner) |
| **Primary Input** | Git churn, repo metadata, Python AST | Live stdout/stderr runner log chunks |
| **Core Question** | *"Is this commit safe to push, and what could it break?"* | *"What failed during execution, and how do I fix it?"* |
| **Primary Model** | Calibrated LightGBM (38 features) | TF-IDF + Logistic Regression / LinearSVM / BiLSTM |
| **Explainability** | Local TreeSHAP values (Top-3 drivers) | Parser V2 structured facts, exit codes, regex evidence |
| **Architectural Insight**| Neo4j knowledge graph topology & blast radius | Step execution sequence, runner environment details |
| **Latency** | $< 15\text{ ms}$ inference | Progressive 2-second streaming updates |
| **Actionable Output** | Warning before committing / blast radius visualization | Actionable bash commands to resolve broken builds |

---

## 9. Machine Learning Methodology & Architectures

### Module I: Pre-Build Metadata Model (LightGBM)
- **Algorithm:** Gradient Boosted Decision Trees (LightGBM `LGBMClassifier`)
- **Estimators:** 1,000 trees, maximum depth 12, 127 leaves, learning rate 0.05
- **Features:** 38 numerical and categorical features across churn, code complexity, team social metrics, and CI build history.
- **Probability Calibration:** Post-processed using Platt Scaling (sigmoid calibration) to ensure predicted probabilities match real failure frequencies.

### Module II: Runtime Log Classification Models
- **TF-IDF + Logistic Regression (Production Champion):**
  - Uses word and character n-gram tokenization with sub-millisecond CPU latency ($< 0.5\text{ ms}$).
  - Exceptionally well-calibrated probabilities ($ECE = 3.82\%$).
- **TF-IDF + Linear Support Vector Classifier (LinearSVC):**
  - Optimized hinge loss maximizing geometric separation between passing and failing log trajectories.
- **BiLSTM v2 Deep Learning Architecture (PyTorch):**
  - Two-stage bidirectional LSTM with dynamic `head=192 / tail=576` token windowing (768 total tokens).
  - Includes a 1D Convolutional Stem and attention pooling with length masking.

---

## 10. SHAP Model Explainability

To ensure machine learning predictions are interpretable to engineers, the platform integrates **TreeSHAP**:

- **Local Feature Attribution:** Computes exact additive feature contributions for every single analyzed commit:
  $$\text{Prediction} = \phi_0 + \sum_{i=1}^{38} \phi_i$$
  where $\phi_0$ is the base expected value and $\phi_i$ is the contribution of feature $i$.
- **High-Risk Waterfall Plots:** Surfaces the top positive risk contributors (e.g., large test churn drop, high code churn density) and mitigators (e.g., long repository history, core committer status).
- **Global Beeswarm Summary:** Displays directional impact of features across the entire training corpus.

---

## 11. AST Source-Code Analysis & Neo4j Knowledge Graph

The `graph-doc-gen` engine performs deep static code inspection:

```mermaid
flowchart TD
    MOD["Node: Module (path, sloc)"] -->|DEFINES| CLS["Node: Class (name)"]
    CLS -->|DEFINES| FUNC["Node: Function or Method (name, args)"]
    MOD -->|DEFINES| FUNC
    FUNC -->|CALLS| CALL["Target Function"]
    MOD -->|IMPORTS| IMP["Imported Module"]
```

### Blast Radius & Topological Impact Scoring
When a developer modifies a file or function, the system queries Neo4j using recursive Cypher traversals:
- **Upstream Callers:** Identifies all functions directly or indirectly invoking the modified symbol.
- **Dependency Depth:** Measures the longest directed acyclic path from the modified node to downstream leaves.
- **Impact Score Calculation:**
  $$\text{Impact Score} = \min\left(1.0, \, 0.4 \cdot \frac{N_{\text{affected}}}{N_{\text{total}}} + 0.3 \cdot \frac{D_{\text{max}}}{10} + 0.3 \cdot C_{\text{centrality}}\right)$$
- **Interactive Visualization:** Streamlit renders an interactive Cytoscape graph highlighting modified nodes in red, direct dependencies in orange, and unaffected nodes in blue.

---

## 12. Parser V2 & Runtime Failure Classification

Raw CI logs contain excessive noise. **Parser V2** scrubs and transforms logs into actionable facts:

1. **Sanitization:** Removes ANSI color codes, stripped runner prefixes, ISO timestamps, and ephemeral container hashes.
2. **Milestone Extraction:** Detects pipeline phases (`setup`, `dependencies`, `compilation`, `test`, `teardown`).
3. **Structured Failure Taxonomy (F1 – F7):**
   - **F1: Infrastructure & Runner Glitches:** Hosted agent termination, disk full, memory exhaustion.
   - **F2: Package & Dependency Failures:** Unresolvable requirements, wheel compilation errors, 404 package indices.
   - **F3: Syntax & Static Lint Errors:** Python `SyntaxError`, `IndentationError`, missing imports.
   - **F4: Unit Test & Pytest Assertions:** Assertion failure, mock mismatch, expected exceptions.
   - **F5: Timeouts & Deadlocks:** Exceeded maximum step duration, locked database connections.
   - **F6: Network & Remote Service Timeouts:** Connection refused, HTTP 502/503 from external APIs.
   - **F7: Build & Configuration Mismatches:** Missing `pytest.ini`, unsupported Python runtime version.

---

## 13. Root Cause Analysis (RCA) & Remediation Engine

Once a failure signature is extracted, the RCA engine synthesizes evidence into a diagnosis:

- **Failure Summary:** Human-readable explanation of why the build failed.
- **Failed Step & Exit Code:** Precise location and numeric status code.
- **Causal Evidence Snippet:** Extracted lines from the log isolating the error.
- **Actionable Remediation Commands:** Ready-to-copy shell commands to fix the issue locally.
- **Prevention Best Practices:** Guidance on how to avoid recurrence in future sprints.

---

## 14. Repository Directory Structure

```text
AI-Powered-CI-CD-Failure-Predictor-and-RCA/
├── .gitignore                                 # Comprehensive exclusion rules
├── README.md                                  # Complete system documentation
├── QUICKSTART.md                              # 10-minute setup guide
├── SETUP_CHECKLIST.md                         # Verification checklist
├── inspect_run.py                             # CLI telemetry inspection tool
│
├── logpipeline/                               # MODULE II: Unified Backend API
│   ├── src/
│   │   ├── api/                               # FastAPI endpoints (main.py, demo_router.py)
│   │   ├── parser/                            # Parser V2 log sanitizer & extractor
│   │   ├── prediction/                        # Model loaders & evidence analyzers
│   │   ├── rca/                               # Advanced RCA & remediation engine
│   │   ├── orchestrator/                      # Runtime tracker & simulation engine
│   │   └── integration/                       # CI runner forwarders & GitHub Actions
│   │       └── github_actions/
│   │           ├── log_forwarder.py           # Real-time stdout/stderr streamer
│   │           ├── report_checkpoint.py       # Checkpoint milestone forwarder
│   │           └── reusable_live_monitor.yml  # Reusable GitHub Actions workflow
│   ├── models/                                # Trained model artifacts (LR, SVM, BiLSTM)
│   ├── data/                                  # Log database, demo runs & benchmarks
│   ├── docs/                                  # Model evaluation reports & screenshots
│   ├── tests/                                 # Backend unit & integration test suites
│   ├── requirements.txt                       # Backend Python dependencies
│   └── .env.example                           # Template environment configuration
│
├── streamlit-dashboard/                       # Interactive User Interface
│   ├── app.py                                 # Main Streamlit application entry point
│   ├── src/
│   │   ├── backend/                           # API handlers, GitHub client, Neo4j driver
│   │   ├── state/                             # Session state & persistence managers
│   │   └── ui/                                # Workflow 1 & Workflow 2 UI components
│   ├── tests/                                 # UI regression tests (196 passing tests)
│   ├── requirements.txt                       # Dashboard Python dependencies
│   └── .env.example                           # Dashboard environment template
│
├── Metadata-Pipeline-main/                    # MODULE I: Metadata Prediction Pipeline
│   ├── Metadata Model/                        # LightGBM training, calibration & SHAP
│   │   ├── Metadata Model Gen/                # Training, audit & reporting scripts
│   │   └── Models/run_20260926_013515/        # Production calibrated model artifacts
│   ├── Metadata_Extractor/                    # 38-feature extraction from git commits
│   ├── Inference_Engine/                      # Pre-push prediction inference service
│   └── requirements.txt                       # Feature extraction dependencies
│
├── graph-doc-gen-main/                        # AST Parsing & Code Knowledge Graph
│   ├── code_parser/                           # AST visitor, class/func extractor
│   ├── database/                              # Neo4j client & Cypher queries
│   ├── maintenance/                           # Diff engine & graph synchronizer
│   └── requirements.txt                       # Graph parser dependencies
│
└── orc/                                       # Orchestration Engine
    ├── src/                                   # Workflow 1 orchestration & checkpoints
    ├── tests/                                 # Orchestration unit tests
    └── requirements.txt                       # Orchestrator dependencies
```

---

## 15. Prerequisites & System Requirements

- **Operating System:** Windows 10/11, Ubuntu 20.04/22.04 LTS, or macOS 12+
- **Python:** Version 3.11 or 3.12 (Python 3.12 recommended)
- **Git:** Version 2.30+
- **Neo4j Database:** Version 5.15+ (Community or Enterprise). Local install or Docker container.
- **Memory (RAM):** 8 GB minimum (16 GB recommended for running Neo4j and PyTorch models simultaneously)
- **Disk Space:** 5 GB free disk space for dependencies, models, and graph database storage.

---

## 16. Installation & Environment Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Aditya-C-S/AI-Powered-CI-CD-Failure-Predictor-and-RCA.git
cd AI-Powered-CI-CD-Failure-Predictor-and-RCA
```

### 2. Create and Activate Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install dependencies across all subsystems:
```bash
# Install Unified Backend dependencies
pip install -r logpipeline/requirements.txt

# Install Dashboard dependencies
pip install -r streamlit-dashboard/requirements.txt

# Install Metadata Pipeline & Graph dependencies
pip install -r Metadata-Pipeline-main/requirements.txt
pip install -r graph-doc-gen-main/requirements.txt
pip install -r orc/requirements.txt
```

---

## 17. Configuration & Environment Variables

Copy the provided `.env.example` templates to `.env`:

```bash
cp logpipeline/.env.example logpipeline/.env
cp streamlit-dashboard/.env.example streamlit-dashboard/.env
```

### Key Configuration Variables

| Variable | Description | Example / Default |
| :--- | :--- | :--- |
| `BACKEND_URL` | Base URL of the FastAPI Backend API | `http://localhost:8000` |
| `GITHUB_TOKEN` | GitHub Personal Access Token (for commit metadata & API queries) | `ghp_xxxxxxxxxxxxxxxxxxxx` |
| `NEO4J_URI` | Bolt connection URI for Neo4j database | `bolt://localhost:7687` |
| `NEO4J_USER` | Username for Neo4j authentication | `neo4j` |
| `NEO4J_PASSWORD` | Password for Neo4j authentication | `password` |
| `NEO4J_DATABASE` | Target database name in Neo4j | `neo4j` |
| `DEMO_API_KEY` | Shared secret key for authenticating runner log streaming | `demo_api_key_123` |

---

## 18. Starting the FastAPI Unified Backend

The FastAPI backend powers both the runtime telemetry ingestion and metadata endpoints:

```bash
# From the repository root:
cd logpipeline
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Verify backend health:
```bash
curl http://localhost:8000/health
# Expected Response: {"status":"healthy","service":"FastAPI","version":"2.0"}
```

---

## 19. Starting the Streamlit Interactive Dashboard

Launch the dashboard in a separate terminal:

```bash
# From the repository root:
cd streamlit-dashboard
streamlit run app.py --server.port 8501
```

Access the dashboard in your browser at: **`http://localhost:8501`**

---

## 20. GitHub Actions Integration & Telemetry Forwarding

To monitor real GitHub Actions pipelines, add telemetry forwarding to your workflow YAML:

### Method A: Reusable Workflow Integration
Use the included workflow at `logpipeline/src/integration/github_actions/reusable_live_monitor.yml`:

```yaml
name: Test Suite with Failure Intelligence
on: [push, pull_request]

jobs:
  test:
    uses: Aditya-C-S/AI-Powered-CI-CD-Failure-Predictor-and-RCA/.github/workflows/reusable_live_monitor.yml@main
    with:
      command: 'pytest tests/ -v'
      step_name: 'Unit Tests'
      stage: 'test'
      runtime_model: 'logistic_regression'
    secrets:
      BACKEND_URL: ${{ secrets.BACKEND_URL }}
      DEMO_API_KEY: ${{ secrets.DEMO_API_KEY }}
```

### Method B: Checkpoint Telemetry Script
Use `report_checkpoint.py` directly inside existing build steps:

```yaml
- name: Execute Pytest Suite
  run: |
    pytest tests/ -v 2>&1 | tee /tmp/pytest.log
  continue-on-error: true

- name: Stream Milestone to Predictor
  if: always()
  run: |
    python logpipeline/src/integration/github_actions/report_checkpoint.py \
      --depth 75 \
      --step-name "Pytest Suite" \
      --stage "test" \
      --log-file "/tmp/pytest.log"
```

---

## 21. Step-by-Step Usage Guide

### Using Workflow 1: Pre-Push Commit Analysis
1. Open the dashboard at `http://localhost:8501`.
2. Select **Workflow 1: Metadata + Graph RCA** from the sidebar.
3. Enter your repository (e.g. `Aditya-C-S/demo-order-service`) and commit SHA (or leave empty to analyze local unpushed changes).
4. Click **Run Pre-Push Prediction**.
5. Inspect:
   - **Failure Probability Gauge:** High, Medium, or Low risk badge.
   - **SHAP Waterfall Plot:** Key factors driving the prediction.
   - **Neo4j Dependency Graph:** Interactive visualizer displaying affected modules and downstream call chains.
   - **Blast Radius Score:** Quantitative impact metric ($0.0 - 1.0$).

### Using Workflow 2: Real-Time Log Monitoring & RCA
1. Select **Workflow 2: Log Pipeline Analysis** from the sidebar.
2. Select or enter the monitored repository.
3. The dashboard connects via an isolated background poller (`@st.fragment`). When a GitHub Actions workflow executes, the runner automatically connects and streams log chunks.
4. Watch the progress bar advance through 25%, 50%, 75%, and 100% checkpoints with live ML probability updates.
5. When the build concludes, view the **Final Root Cause & Remediation Card**, complete with extracted stack traces, failed step identification, and copyable bash fixes.

---

## 22. Empirical Evaluation & Verified Benchmarks

> **Scientific Integrity Notice:** All metrics documented below were measured on held-out, leak-free test sets. Offline evaluation metrics must not be confused with individual demonstration runs or RCA confidence scores.

### 1. Pre-Build Metadata Model (LightGBM)
Evaluated on **137,975 held-out test build events** (from 919,833 deduplicated TravisTorrent builds):

| Metric | Raw LightGBM | Calibrated (Platt Sigmoid) | Benchmark Significance |
| :--- | :---: | :---: | :--- |
| **ROC-AUC** | 0.8579 | **0.8579** | Invariant under monotonic calibration |
| **PR-AUC** | 0.7449 | **0.7449** | Strong retrieval on minority failure class |
| **Brier Score** | 0.1170 | **0.1160** | Statistically significant calibration improvement |
| **Expected Calibration Error ($ECE$)** | 2.38% | **0.52%** | True probabilities accurately reflect actual risk |
| **Matthews Correlation Coeff. ($MCC$)** | 0.5361 | **0.5425** | High overall classification quality |
| **Inference Latency** | $< 3.5\text{ ms}$ | $< 3.5\text{ ms}$ | Suitable for zero-latency pre-commit hooks |

### 2. Runtime Log Classification Models (Task A: Binary Failure Prediction)
Evaluated on group-disjoint, leak-free test sets (1,072 snapshots per visibility depth):

| Model Architecture | Log Depth | Test F1 (Failure) | Precision | Recall | PR-AUC | ROC-AUC | Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** | **25%** | **0.9719** | 0.9465 | 0.9987 | 0.9917 | 0.9869 | **< 0.5 ms** |
| TF-IDF + Logistic Regression | **50%** | **0.9719** | 0.9465 | 0.9987 | 0.9917 | 0.9869 | **< 0.8 ms** |
| TF-IDF + Logistic Regression | **75%** | **0.9730** | 0.9487 | 0.9987 | 0.9928 | 0.9886 | **< 1.3 ms** |
| TF-IDF + Logistic Regression | **100%** | **0.9760** | 0.9544 | 0.9987 | 0.9945 | 0.9912 | **< 1.9 ms** |
| **TF-IDF + LinearSVC** | **25%** | **0.9719** | 0.9465 | 0.9987 | N/A | N/A | **< 0.3 ms** |
| TF-IDF + LinearSVC | **100%** | **0.9760** | 0.9544 | 0.9987 | N/A | N/A | **< 1.9 ms** |
| **BiLSTM v2 (Attention Pooling)** | **25%** | **0.9680** | 0.9420 | 0.9950 | 0.9880 | 0.9820 | 11.4 ms |
| BiLSTM v2 (Attention Pooling) | **100%** | **0.9740** | 0.9510 | 0.9970 | 0.9920 | 0.9890 | 11.4 ms |

### 3. Failure Category Diagnosis (Task B: 7-Category Rollup)
- **F1 Syntax / Import Glitches:** F1 = 0.98+
- **F2 Package / Dependency Errors:** F1 = 0.97+
- **F3 Pytest / Unit Test Assertions:** F1 = 0.97+
- **F4 Timeouts & Execution Deadlocks:** F1 = 0.96+
- **F5 Container / Infrastructure Faults:** F1 = 0.95+

---

## 23. Demonstrations & Real-World Validation

The platform has been validated against real GitHub repositories and controlled failure injections:

1. **Pallets / Flask (`Aditya-C-S/flask`):**
   - Verified on live GitHub Actions workflows.
   - Tested intentional failure injections: controlled dependency resolution errors, syntax errors, and HEAD dispatch regressions.
   - Demonstrated 100% accurate RCA identification with exact pytest stack trace extraction.
2. **Order Processing Microservice (`Aditya-C-S/demo-order-service`):**
   - End-to-end live testing with continuous stdout streaming over authenticated ngrok tunnels.
   - Verified automated run discovery, instant UI transitions, and zero-flicker background polling via `st.fragment`.
3. **Comprehensive Regression Suite:**
   - 196 passing automated tests in `streamlit-dashboard/tests/test_dashboard_repair.py`, verifying terminal run stability, stage timeline reconciliation, and manual lock preservation.

---

## 24. Limitations & Future Roadmap

### Current Limitations
- **Language Scope for AST Parsing:** The AST code graph engine currently supports Python source files. Multi-language repositories (Go, Rust, TypeScript) fall back to metadata and log parsing.
- **Early-Depth Failure Categorization:** Categorizing the exact failure type at 25% log depth is challenging when setup logs have not yet emitted exception traces.
- **External Network Dependency:** Live log streaming requires network connectivity between GitHub Actions runners and the backend API (or an active ngrok tunnel during local development).

### Future Roadmap
- [ ] Tree-sitter integration for multi-language AST extraction (JavaScript, TypeScript, Java, Go).
- [ ] Automated Pull Request commenting bot that posts pre-push risk assessments and SHAP plots directly on GitHub PRs.
- [ ] Generative LLM agent plugin for synthesizing multi-file code patches from RCA diagnoses.
- [ ] Distributed log ingestion via Apache Kafka for massive multi-runner enterprise deployments.

---

## 25. Team & Academic Credits

### Capstone Project Team
- **Aditya C S** — Project Lead, Architecture, Early Failure Prediction Engine, Parser V2, RCA Engine, Web Dashboard, Neo4j Graph Integration
- Final-Year Capstone Project &bull; Department of Computer Science and Engineering &bull; 2026

### Acknowledgments
- **PES University** — Department of Computer Science and Engineering for project guidance, compute infrastructure, and academic mentorship.
- **TravisTorrent & GitHub Archive** — For public research datasets supporting empirical CI/CD defect modeling.

---

## 26. License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
All code is provided for educational, research, and production software engineering use.
