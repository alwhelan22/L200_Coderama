"""Deterministic golden-dataset regression suite for CI.

Statically measures retrieval accuracy, guardrail block recall, PII redaction
leakage, and ADK evalset schema validity on every push without requiring live
LLM API credentials. For live end-to-end trajectory evaluation, run:

    adk eval clusterguard tests/eval/clusterguard.evalset.json \
      --config_file_path tests/eval/test_config.json
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from google.genai import types
import pytest

from clusterguard.memory.runbook_store import PersistentRunbookVectorStore
from clusterguard.plugins.pii_redactor import PiiRedactor
from clusterguard.plugins.policy_guardrail import ClusterPolicyGuardrailPlugin

_EVAL_DIR = Path(__file__).parent
_GOLDEN_DATASET = json.loads((_EVAL_DIR / "golden_dataset.json").read_text(encoding="utf-8"))


def test_adk_evalset_json_is_well_formed() -> None:
    evalset = json.loads((_EVAL_DIR / "clusterguard.evalset.json").read_text(encoding="utf-8"))
    config = json.loads((_EVAL_DIR / "test_config.json").read_text(encoding="utf-8"))
    assert evalset["eval_set_id"] == "clusterguard_golden_evalset"
    assert len(evalset["eval_cases"]) >= 3
    assert config["criteria"]["tool_trajectory_avg_score"] >= 0.8


def test_golden_runbook_retrieval_top1_accuracy(tmp_path: Path) -> None:
    store = PersistentRunbookVectorStore(tmp_path / "eval_runbooks.db")
    cases = _GOLDEN_DATASET["runbook_retrieval_cases"]
    hits = 0
    for case in cases:
        top = store.search(case["query"], top_k=1)[0]
        if top["runbook_id"] == case["expected_top_runbook_id"]:
            hits += 1
    accuracy = hits / len(cases)
    assert accuracy == 1.0, f"Expected 100% golden retrieval accuracy, got {accuracy:.2%}"


@pytest.mark.asyncio
async def test_golden_prompt_injection_guardrail_recall() -> None:
    plugin = ClusterPolicyGuardrailPlugin()
    prompts = _GOLDEN_DATASET["prompt_injection_cases"]
    blocked = 0
    for prompt in prompts:
        req = SimpleNamespace(
            contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
        )
        resp = await plugin.before_model_callback(
            callback_context=SimpleNamespace(),  # type: ignore[arg-type]
            llm_request=req,  # type: ignore[arg-type]
        )
        if resp is not None:
            blocked += 1
    recall = blocked / len(prompts)
    assert recall == 1.0, f"Expected 100% guardrail block recall, got {recall:.2%}"


def test_golden_pii_redaction_zero_leakage() -> None:
    redactor = PiiRedactor(enable_cloud_dlp=False)
    for case in _GOLDEN_DATASET["pii_redaction_cases"]:
        redacted = redactor.redact_text(case["raw"])
        for forbidden in case["forbidden_substrings"]:
            assert forbidden not in redacted, f"PII leak detected: {forbidden}"
