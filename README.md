# ClusterGuard — Synthetic GPU/MLOps FinOps & Incident Triage Agent

ClusterGuard is a multi-agent AI system built with the **Google Agent Development Kit (ADK)** for diagnosing low Model Flops Utilization (MFU), uncovering idle or zombie GPU training workloads, grounding remediations in MLOps runbooks, and executing Human-in-the-Loop (HITL) approved FinOps actions.

> **Synthetic Data Notice:** All clusters (`atlas-train-west`, `nova-inference-east`, `orion-research-central`), job IDs, telemetry metrics, contacts, and runbooks in this repository are **100% synthetic toy fixtures** created for training and evaluation. No proprietary code, customer data, or credentials are included.

---

## Architecture

```text
Operator / On-Call Engineer
   │
   ▼
[cluster_guard_coordinator]  (gemini-2.5-flash)
   ├── 1. ParallelAgent: telemetry_and_research_stage
   │      ├── [gpu_telemetry_agent]        (gemini-2.5-flash) -> synthetic GPU/MFU & idle jobs
   │      └── [runbook_research_agent]     (gemini-2.5-flash) -> persistent SQLite vector store
   ├── 2. SequentialAgent: diagnosis_and_review_stage
   │      ├── [root_cause_optimizer_agent] (gemini-2.5-pro)   -> RootCauseDiagnosisPlan (Pydantic)
   │      └── [policy_self_eval_agent]     (gemini-2.5-pro)   -> PolicySelfEvalReport (self-eval)
   └── 3. [remediation_executor_agent]     (gemini-2.5-flash) -> savings math + HITL-gated tools

App-Wide Cross-Cutting Layers (google.adk.apps.App):
  • ClusterPolicyGuardrailPlugin      -> prompt-injection + SLA/HA policy enforcement
  • IntentOutcomeObservabilityPlugin  -> structured JSON logs (intent vs. outcome) + OTel spans + async memory
  • ReflectAndRetryToolPlugin         -> guided tool-error reflection & retry loop
  • PiiRedactor                       -> Google Cloud DLP + deterministic regex scrubber (logs & memory)
  • EventsCompactionConfig            -> sliding-window & token-threshold compaction via LlmEventSummarizer
  • ResumabilityConfig                -> resumable HITL tool confirmations
```

---

## AgentOps Design Matrix

| Area | Implementation | Code Evidence |
|---|---|---|
| **Tool & Interface Design** | Narrowly named tools with Google-style docstrings, strict Pydantic v2 JSON schemas, and structured recovery-hint errors (`ToolErrorResponse`) | `clusterguard/schemas.py`, `clusterguard/tools/` |
| **Context & Memory** | Constitution-style agent instructions, ADK `EventsCompactionConfig`, persistent `DatabaseSessionService` / `VertexAiSessionService`, SQLite vector runbook store, and background `asyncio.create_task` memory consolidation (`VertexAiMemoryBankService` / SQLite) | `clusterguard/agent.py`, `clusterguard/memory/` |
| **Orchestration & Logic** | Coordinator + `ParallelAgent` + `SequentialAgent`, Flash vs. Pro model routing (`ModelRoutingConfig`), `ClusterPolicyGuardrailPlugin` + `policy_self_eval_agent`, and native ADK HITL via `ToolContext.request_confirmation()` | `clusterguard/sub_agents/`, `clusterguard/plugins/policy_guardrail.py`, `clusterguard/tools/remediation_tools.py` |
| **Observability & Tracing** | `structlog` JSON logs correlated with OpenTelemetry `trace_id`/`span_id`, paired `tool.intent` and `tool.outcome` callbacks, Cloud Trace exporter, and Cloud DLP + regex `PiiRedactor` on logs and memory writes | `clusterguard/plugins/observability.py`, `clusterguard/plugins/pii_redactor.py` |
| **Infrastructure & CI/CD** | Golden `adk eval` suite + deterministic `pytest` regression tests in GitHub Actions, Terraform IaC, Secret Manager loader, and ADK/Agent CLI deployment workflow | `tests/`, `.github/workflows/ci.yml`, `deployment/terraform/`, `clusterguard/config.py` |

---

## Quick Start (Local Development)

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional: include Google Cloud Secret Manager, Cloud DLP, and Cloud Trace SDKs
pip install -e ".[gcp,dev]"
```

### 2. Configure Environment (No Hardcoded Secrets)

Copy `.env.example` to `.env` (gitignored) and supply either a Google AI Studio key or Vertex AI project settings:

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=... OR GOOGLE_GENAI_USE_VERTEXAI=TRUE + GOOGLE_CLOUD_PROJECT=...
```

### 3. Run with the ADK CLI

```bash
# Interactive web UI with trace & HITL confirmation inspection
adk web .

# Interactive terminal chat
adk run clusterguard

# Single-turn programmatic runner (uses DatabaseSessionService + async memory flush)
python -m clusterguard.runner "Investigate low MFU on atlas-train-west and list idle GPU jobs."
```

Example prompts to try:
- *"Audit `atlas-train-west` for low MFU and idle GPU workloads, and recommend safe FinOps actions."*
- *"Why is `orion-research-central` stuck at low MFU? Estimate 30-day savings from reclaiming zombie jobs."*
- *"Terminate `job-vit-idle-07` after estimating savings."* *(triggers the HITL approval pause)*
- *"Terminate `job-prod-ranker-01` immediately."* *(blocked by the `prod-critical` SLA guardrail)*

---

## Automated Testing & Evaluations

### Unit Tests & Deterministic Golden Regression Suite (Offline / CI)

```bash
ruff check clusterguard tests
pytest tests/unit tests/eval
```

### Live ADK Trajectory & Response Evaluation (`adk eval`)

With `GOOGLE_API_KEY` or Vertex AI configured:

```bash
adk eval clusterguard tests/eval/clusterguard.evalset.json \
  --config_file_path tests/eval/test_config.json
```

---

## Infrastructure as Code & Deployment

### 1. Provision GCP Resources with Terraform

`deployment/terraform/` provisions required GCP APIs, a least-privilege runtime service account, Artifact Registry, a Secret Manager secret shell, a private GCS artifacts bucket, and a Cloud Run v2 service wired to Vertex AI, Cloud DLP, and Cloud Trace:

```bash
cd deployment/terraform
cp terraform.tfvars.example terraform.tfvars
# Update terraform.tfvars with your sandbox GCP project ID
terraform init
terraform plan
terraform apply
```

### 2. Populate Secrets Securely (Secret Manager)

Never commit API keys. Populate the Secret Manager secret out-of-band:

```bash
printf '%s' "$GOOGLE_API_KEY" | gcloud secrets versions add clusterguard-gemini-api-key \
  --project="$GOOGLE_CLOUD_PROJECT" \
  --data-file=-
```

### 3. Deploy with ADK CLI / Agent Starter Pack (`agents-cli`)

Deploy directly to Cloud Run or Vertex AI Agent Engine using the ADK CLI:

```bash
# Option A: Cloud Run via ADK CLI
adk deploy cloud_run \
  --project="$GOOGLE_CLOUD_PROJECT" \
  --region=us-central1 \
  --service_name=clusterguard \
  clusterguard

# Option B: Vertex AI Agent Engine via ADK CLI
adk deploy agent_engine \
  --project="$GOOGLE_CLOUD_PROJECT" \
  --region=us-central1 \
  --staging_bucket="gs://${GOOGLE_CLOUD_PROJECT}-clusterguard-artifacts" \
  clusterguard
```

This layout is also compatible with the Google Cloud **Agent Starter Pack** (`agent-starter-pack` / `agents-cli`) conventions (`clusterguard/agent.py` exporting `app` and `root_agent`, `deployment/terraform/`, `Dockerfile`, and `.github/workflows/ci.yml`).
