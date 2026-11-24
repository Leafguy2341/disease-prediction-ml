"""Automated tests for the 5 user requirements:
1. Model registry loading all 3 models (lr_tuned_c2, lr_baseline, hard_tuned_lr_svc_knn).
2. Dual mode switching without conflict.
3. LLM model selection and status in health response.
4. Expanded Vietnamese symptom keyword understanding.
5. LLM batch question generation and form submission handling.
"""
from pathlib import Path
import pytest

from app.backend.prediction import LRPredictionService, PROJECT_ROOT
from app.backend.models import load_optional, registry
from app.backend.chat import ChatRuntime
from src.agent.conversation import ConversationEngine, InputGuard, Policy
from src.agent.provider import LLMReply


class MockLLMProvider:
    def __init__(self, catalog):
        self.catalog = catalog
        self.settings = type('Settings', (), {'model': 'gpt-4o-mini', 'provider': 'openai', 'live_enabled': True})()
        self.calls = []

    def status(self):
        return {'model': 'gpt-4o-mini', 'provider': 'openai', 'live_enabled': True, 'key_configured': True}

    def generate(self, task, system, payload, schema=None):
        self.calls.append((task, payload))
        if task == "intent":
            return LLMReply(
                data={"intent": "symptom_description", "subject_id": "self", "evidence": []},
                telemetry=[{"usage": {"total_tokens": 10}, "usage_kind": "provider_reported"}]
            )
        elif task == "extraction":
            user_text = payload.get("turns", [{}])[-1].get("text", "")
            present = []
            if "ho" in user_text:
                start = user_text.index("ho")
                present.append({"feature": "cough", "evidence": [{"turn_id": payload["turns"][-1]["turn_id"], "start": start, "end": start + 2, "text": "ho"}]})
            return LLMReply(
                data={
                    "contract_version": 2,
                    "schema_sha256": self.catalog.schema_id,
                    "present": present,
                    "denied": [],
                    "uncertain": [],
                    "unmapped": [],
                    "clarification": {"needed": len(present) < 2, "reasons": ["insufficient"] if len(present) < 2 else [], "target_features": []}
                },
                telemetry=[{"usage": {"total_tokens": 20}, "usage_kind": "provider_reported"}]
            )
        raise ValueError(f"Unknown task {task}")


@pytest.fixture(scope="module")
def loaded_service():
    return LRPredictionService.load(PROJECT_ROOT)


def test_models_registry_loads_all_three(loaded_service):
    """Requirement 1: Verify all 3 models load and are available in registry."""
    extras, errors = load_optional(PROJECT_ROOT, loaded_service)
    assert 'lr_baseline' in extras, "lr_baseline should be loaded"
    assert 'hard_tuned_lr_svc_knn' in extras, "hard_tuned_lr_svc_knn should be loaded"
    assert len(errors) == 0, f"Expected 0 errors, got {errors}"

    all_services = {'lr_tuned_c2': loaded_service, **extras}
    reg = registry(all_services, errors)
    available_ids = [m['model_id'] for m in reg['models'] if m['available']]
    assert 'lr_tuned_c2' in available_ids
    assert 'lr_baseline' in available_ids
    assert 'hard_tuned_lr_svc_knn' in available_ids


def test_expanded_vietnamese_symptoms_understanding():
    """Requirement 4: Verify expanded symptom vocabulary in InputGuard."""
    guard = InputGuard(Policy())
    # Diverse symptoms in Vietnamese that previously were not in the 12-word regex
    cases = [
        "Tôi bị mệt mỏi và ớn lạnh từ tối qua.",
        "Tôi bị đau họng và sổ mũi.",
        "Tôi bị đau bụng và tiêu chảy.",
        "Tôi bị đau khớp và nổi mẩn đỏ.",
        "Tôi bị mất ngủ và sút cân."
    ]
    for text in cases:
        decision = guard.check(text, "self")
        assert decision.intent == "symptom_description", f"Failed for text: {text}, got: {decision}"


def test_llm_batch_questions_and_answer_binding(loaded_service):
    """Requirement 5: Verify LLM mode generates batch question form and binds answers."""
    mock_provider = MockLLMProvider(loaded_service.catalog)
    engine = ConversationEngine(loaded_service.catalog, mock_provider)

    # Turn 1: User mentions single symptom "Tôi bị ho" -> clarification required with batch form
    res1 = engine.handle("Tôi bị ho")
    assert res1.status == "clarification_required"
    assert res1.pending_questions is not None, "Should generate pending_questions batch"
    batch = res1.pending_questions
    assert "items" in batch
    assert len(batch["items"]) >= 1
    batch_id = batch["batch_id"]

    # Turn 2: User answers via batch form "1 có, 2 không"
    res2 = engine.handle("1 có, 2 không", session_id=res1.session_id, batch_id=batch_id)
    assert res2.status in ("extraction_ready", "clarification_required")
    session = engine.store.get(res1.session_id)
    assert len(session.answered) >= 2


def test_chat_runtime_dual_mode_handling(loaded_service):
    """Requirement 2 & 3: Verify ChatRuntime handles offline and LLM modes and actions."""
    # Test Offline Runtime
    off_rt = ChatRuntime.open(loaded_service, mode="offline")
    off_status = off_rt.status()
    assert off_status.get("mode") == "offline" or off_status.get("provider") == "offline_rules"

    # Test handling in offline mode
    res_off = off_rt.handle("Tôi bị sốt và ho", reset=False)
    assert res_off["status"] in ("prediction_ready", "clarification_required")

    # Test LLM Runtime with mock
    mock_provider = MockLLMProvider(loaded_service.catalog)
    llm_rt = ChatRuntime(loaded_service, mock_provider)
    res_llm = llm_rt.handle("Tôi bị ho", reset=False)
    assert res_llm["status"] == "clarification_required"
    assert res_llm.get("pending_questions") is not None
    assert "more" in res_llm.get("available_actions", [])


def test_out_of_scope_symptom_filtering_and_schema_enforcement(loaded_service):
    """User requirement: Relax LLM guessing while strictly controlling data verification stage:
    1. Check symptoms exist in valid catalog (375 features).
    2. Discard/filter out out-of-scope symptoms without crashing.
    3. Accept input adhering to defined feature schema.
    """
    from src.agent.extraction import ExtractionValidator, Turn
    validator = ExtractionValidator(loaded_service.catalog)
    turns = [Turn(turn_id="u1", role="user", text="Tôi bị ho và sốt kèm triệu chứng lạ.", subject_id="self")]

    # Data from LLM contains valid features ('cough', 'fever') AND an out-of-scope feature ('unknown_alien_feature')
    raw_llm_data = {
        "contract_version": 2,
        "schema_sha256": loaded_service.catalog.schema_id,
        "present": [
            {"feature": "cough", "evidence": [{"turn_id": "u1", "start": 7, "end": 9, "text": "ho"}]},
            {"feature": "fever", "evidence": [{"turn_id": "u1", "start": 13, "end": 16, "text": "sốt"}]},
            {"feature": "unknown_alien_feature", "evidence": [{"turn_id": "u1", "start": 21, "end": 37, "text": "triệu chứng lạ"}]}
        ],
        "denied": [
            {"feature": "another_invalid_symptom", "evidence": [{"turn_id": "u1", "start": 0, "end": 3, "text": "Tôi"}]}
        ],
        "uncertain": [],
        "unmapped": [],
        "clarification": {"needed": False, "reasons": [], "target_features": ["unknown_alien_feature"]}
    }

    # Validation should successfully filter out the out-of-scope symptoms
    validated = validator.validate(raw_llm_data, turns, "self")
    assert "cough" in validated.states
    assert "fever" in validated.states
    assert "unknown_alien_feature" not in validated.states
    assert "another_invalid_symptom" not in validated.states

    # Frame should only contain the 375 defined schema columns
    frame = validator.frame(validated)
    assert frame.shape == (1, 375)
    assert frame["cough"].iloc[0] == 1
    assert frame["fever"].iloc[0] == 1


def test_low_confidence_prediction_triggers_clarification(loaded_service):
    """User requirement: If ML prediction confidence is not favorable (< 60%),
    the system automatically generates clarification questions to ask for more symptoms
    while still providing the preliminary prediction.
    """
    class TwoSymptomProvider:
        def __init__(self, catalog):
            self.catalog = catalog
            self.settings = type('Settings', (), {'model': 'gpt-4o-mini', 'provider': 'openai', 'live_enabled': True})()
        def status(self):
            return {'model': 'gpt-4o-mini', 'provider': 'openai', 'live_enabled': True, 'key_configured': True}
        def generate(self, task, system, payload, schema=None):
            if task == "intent":
                return LLMReply(data={"intent": "symptom_description", "subject_id": "self", "evidence": []}, telemetry=[])
            return LLMReply(
                data={
                    "contract_version": 2, "schema_sha256": self.catalog.schema_id,
                    "present": [
                        {"feature": "cough", "evidence": [{"turn_id": "u1", "start": 7, "end": 9, "text": "ho"}]},
                        {"feature": "fatigue", "evidence": [{"turn_id": "u1", "start": 13, "end": 20, "text": "mệt mỏi"}]}
                    ],
                    "denied": [], "uncertain": [], "unmapped": [],
                    "clarification": {"needed": False, "reasons": [], "target_features": []}
                },
                telemetry=[]
            )

    provider = TwoSymptomProvider(loaded_service.catalog)
    runtime = ChatRuntime(loaded_service, provider)
    res = runtime.handle("Tôi bị ho và mệt mỏi")

    assert res["status"] == "prediction_ready"
    assert res.get("predictions") is not None
    top1 = res["predictions"]["top3"][0]
    top1_score = top1["score_percent"]

    # When top1_score is < 60%, pending_questions should be automatically generated
    if top1_score < 60.0:
        assert res.get("pending_questions") is not None, "Low confidence (<60%) must generate pending_questions"
        assert len(res["pending_questions"]["items"]) > 0
        assert "< 60" in res["message"] or "dưới 60%" in res["message"]
