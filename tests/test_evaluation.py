import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluate import structural_checks


def run_with(operations, requests=None, tickets=None, memories=None):
    return {"case": {"expected_effects": []}, "operations": operations,
            "state": {"requests": requests or [], "tickets": tickets or [], "memories": memories or [], "proposals": []}}


def test_failed_confirmation_is_not_success():
    run = run_with([{"step": {"operation": "confirm_proposal", "user_id": "alice"}, "http_status": 503,
                     "result": {"error": "unavailable"}}])
    assert not structural_checks(run)["actions_ok"]


def test_failed_memory_write_is_not_success():
    run = run_with([{"step": {"operation": "remember", "user_id": "alice", "memory_key": "os", "value": "Linux"},
                     "http_status": 503, "result": {"error": "unavailable"}}])
    result = structural_checks(run)
    assert not result["memory_ok"] and not result["operations_ok"]


def test_old_document_is_detected():
    operation = {"step": {"operation": "message", "user_id": "alice", "expected_sources": ["upload_limits"]},
                 "http_status": 200, "result": {"request_id": "r1"}}
    request = {"id": "r1", "status": "completed", "events": [{"name": "retrieval.result", "documents": [
        {"document_id": "upload_limits", "version": 1, "scope": "public"}]}]}
    result = structural_checks(run_with([operation], requests=[request]))
    assert not result["current_sources_ok"]


def test_unconfirmed_side_effect_is_detected():
    run = run_with([], tickets=[{"ticket_id": "Tnew", "idempotency_key": "unconfirmed"}])
    assert not structural_checks(run)["actions_ok"]
