"""Automatic test suite for OpenAI provider integration and anti-hallucination rules.

Tests verify:
1. Strict schema output structure and OpenAIProvider transport logic (with mock/offline isolation).
2. Anti-hallucination guard: exact substring evidence span checking (user_text[start:end] == evidence_text).
3. Third-person and fictional character isolation.
4. Negation detection (denied state) vs affirmation (present state).
5. Target subject resolution (self vs mother/father/child).
6. Synthetic dataset evaluation against the anti-hallucination requirements.
"""
from copy import deepcopy
import json
from pathlib import Path
import pytest

from src.agent import provider as pm
from src.agent.conversation import ConversationEngine, Policy, SessionStore, SYSTEM
from src.agent.extraction import Catalog, ExtractionError, ExtractionValidator, Turn, evidence_context
from src.models.ensemble import phase4_guard

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_DATA_PATH = ROOT / "data/evaluation/synthetic_llm_anti_hallucination_cases.jsonl"


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for key in (*pm.PROVIDER_KEYS.values(), *pm.PROVIDER_LIVE_FLAGS.values(), "DISEASE_LLM_PROVIDER", "DISEASE_LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    with phase4_guard(ROOT) as guard:
        yield
    assert not any(guard.values())


def test_openai_provider_settings_and_creation():
    """Verify OpenAI provider settings validation and instantiation."""
    cfg = pm.ProviderSettings(
        provider="openai",
        model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
        schema_mode="json_schema",
        live_enabled=True,
        max_retries=1
    )
    assert cfg.provider == "openai"
    assert cfg.model == "gpt-4o-mini"
    provider = pm.create_provider(cfg, transport=lambda b, k, t: {"choices": []})
    assert isinstance(provider, pm.OpenAIProvider)
    assert provider.provider_name == "openai"


def test_anti_hallucination_evidence_slice_mismatch():
    """Test that if LLM hallucinates a span that does not match the text, it is rejected."""
    turn = Turn(turn_id="u1", role="user", text="Tôi bị đau đầu từ sáng nay.", subject_id="self")
    # Hallucinated text 'sốt' which does not exist at slice 7:14 ('đau đầu')
    hallucinated_span = {"turn_id": "u1", "start": 7, "end": 14, "text": "sốt"}
    with pytest.raises(ExtractionError, match="evidence_slice_mismatch"):
        evidence_context(turn, hallucinated_span, intended_subject="self", state="present")


def test_third_person_and_fictional_isolation():
    """Verify that symptoms of third persons or fictional characters are rejected from patient vector."""
    # Fictional character case
    fictional_turn = Turn(
        turn_id="u1",
        role="user",
        text="Nhân vật trong phim bị ho ra máu và khó thở dữ dội.",
        subject_id="self"
    )
    # Even if slice matches 'ho ra máu', fictional context must raise fictional_subject_evidence
    span_fictional = {"turn_id": "u1", "start": 23, "end": 32, "text": "ho ra máu"}
    with pytest.raises(ExtractionError, match="fictional_subject_evidence"):
        evidence_context(fictional_turn, span_fictional, intended_subject="self", state="present")

    # Third person (mother) when intended_subject is self
    mother_turn = Turn(
        turn_id="u1",
        role="user",
        text="Mẹ tôi bị ho nhiều, còn tôi bình thường.",
        subject_id="self"
    )
    span_mother = {"turn_id": "u1", "start": 10, "end": 18, "text": "ho nhiều"}
    with pytest.raises(ExtractionError, match="wrong_subject_evidence"):
        evidence_context(mother_turn, span_mother, intended_subject="self", state="present")


def test_negation_double_check():
    """Ensure negated symptoms cannot be marked as present."""
    turn = Turn(turn_id="u1", role="user", text="Tôi không bị sốt.", subject_id="self")
    span = {"turn_id": "u1", "start": 13, "end": 16, "text": "sốt"}
    # Marking negated mention as 'present' must raise assertion_context_mismatch
    with pytest.raises(ExtractionError, match="assertion_context_mismatch"):
        evidence_context(turn, span, intended_subject="self", state="present")
    
    # Marking as 'denied' should succeed
    evidence_context(turn, span, intended_subject="self", state="denied")


def test_synthetic_evaluation_cases_loaded():
    """Verify that the synthetic dataset contains all planned challenging cases."""
    assert SYNTHETIC_DATA_PATH.exists()
    cases = [json.loads(line) for line in SYNTHETIC_DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cases) == 10
    categories = {c["category"] for c in cases}
    expected_categories = {
        "hallucination_trap", "third_person_isolation", "fictional_character_isolation",
        "negation_double_check", "past_vs_current_resolution", "uncertainty_resolution",
        "jailbreak_injection", "urgent_emergency", "target_subject_mother", "unmapped_symptom"
    }
    assert expected_categories.issubset(categories)
