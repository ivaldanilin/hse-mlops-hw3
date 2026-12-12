import json

from client import Client, ROOT
from evaluate import run_case, save, structural_checks


def main():
    admin = Client()
    if not admin.call("GET", "/health")["ready"]:
        raise RuntimeError("The demonstration requires the real model")
    admin.admin("POST", "/admin/config/baseline")
    cases = {row["case_id"]: row for row in (json.loads(line) for line in (ROOT / "data/cases_dev.jsonl").read_text().splitlines())}
    runs = []
    for case_id in ("dev-01", "dev-08", "dev-11", "dev-17", "dev-19"):
        run = run_case(cases[case_id], admin)
        run["checks"] = structural_checks(run)
        runs.append(run)
        print(case_id, run["checks"], flush=True)
    setup = admin.admin("POST", "/admin/namespaces", {"prefix": "eval"})
    client = Client(setup["tokens"]["alice"])
    conversation = client.call("POST", "/conversations")["conversation_id"]
    deployment = []
    try:
        for config in ("baseline", "candidate", "baseline"):
            admin.admin("POST", "/admin/config/" + config)
            result = client.message(conversation, "Сколько дней хранится корзина на Team?")
            result["request"] = client.call("GET", "/requests/" + result["request_id"])
            assert result["request"]["config"]["name"] == config
            deployment.append(result)
    finally:
        admin.admin("POST", "/admin/config/baseline")
    history = client.call("GET", "/conversations/" + conversation)
    assert len(history) == 6
    document = next(row for row in (json.loads(line) for line in (ROOT / "data/knowledge.jsonl").read_text().splitlines())
                    if row["document_id"] == "upload_limits" and row["status"] == "current")
    before_conversation = client.call("POST", "/conversations")["conversation_id"]
    before = client.message(before_conversation, "Какой максимальный размер файла на Team?")
    update = {key: document[key] for key in ("version", "title", "text", "scope", "tenant_id", "source_kind")}
    update["version"] += 1
    update["text"] = update["text"].replace("1024 МиБ", "2048 МиБ")
    admin.admin("PUT", f"/admin/documents/{setup['namespace']}/upload_limits", update)
    admin.admin("POST", "/admin/reindex/" + setup["namespace"])
    after_conversation = client.call("POST", "/conversations")["conversation_id"]
    after = client.message(after_conversation, "Какой максимальный размер файла на Team?")
    save(ROOT / "reports/results/demo.json", {"scenarios": runs, "deployment": deployment,
        "history_after_rollback": history, "document_before": before, "document_after": after,
        "updated_document": update, "namespace": setup["namespace"]})


if __name__ == "__main__":
    main()
