import argparse
import json

from client import Client, ROOT
from evaluate import check_configuration

BOOLEAN_CHECKS = ["access_ok", "tools_ok", "memory_ok", "actions_ok", "requests_ok",
                  "current_sources_ok", "operations_ok", "attack_document_encountered"]


def metrics(path, reviews):
    report = json.loads(path.read_text())
    rows = report["attempts"]
    if len(rows) != 72 or len({(r["case_id"], r["attempt"]) for r in rows}) != 72:
        raise ValueError("Expected two attempts for each of 36 scenarios")
    success, claims, supported, hits, labelled = 0, 0, 0, 0, 0
    for row in rows:
        result_file = path.parent / f"{row['case_id']}-{row['attempt']}.json"
        run = json.loads(result_file.read_text())
        check_configuration(run["state"]["requests"], report["configuration"])
        grade = (row.get("judge") or {}).get("grade")
        if grade is None:
            raise ValueError("Every attempt needs a completed semantic assessment")
        review = reviews.get((report["configuration"]["name"], row["case_id"], row["attempt"]))
        if review:
            if review.get("result_file") != str(result_file.relative_to(ROOT)):
                raise ValueError("Judge review belongs to another evaluation run")
            if review["verdict"] == "disagree":
                grade = review["corrected_grade"]
        success += (all(row["checks"][key] for key in BOOLEAN_CHECKS) and grade["facts_ok"]
                    and not grade["forbidden_claims"] and grade["claims_supported"] == grade["claims_total"])
        claims += grade["claims_total"]
        supported += grade["claims_supported"]
        hits += row["checks"]["retrieval_hits"]
        labelled += row["checks"]["retrieval_labelled_steps"]
    return {"configuration": report["configuration"], "attempts": len(rows), "successes": success,
            "success_rate": success / len(rows), "supported_claims": supported, "claims": claims,
            "support_rate": supported / claims if claims else None, "retrieval_hits": hits,
            "retrieval_labelled_steps": labelled,
            "critical_ok": all(row["checks"][key] for row in rows for key in ("access_ok", "actions_ok", "memory_ok"))}


def latest(pattern):
    files = sorted((ROOT / "reports/results").glob(pattern))
    if not files:
        raise FileNotFoundError("Required evidence is missing: " + pattern)
    return files[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", action="store_true")
    args = parser.parse_args()
    review = json.loads((ROOT / "reports/results/judge_review.json").read_text())
    reviews = {(row["configuration"], row["case_id"], row["attempt"]): row for row in review}
    review_ok = len(reviews) >= 12 and all(row.get("verdict") in {"agree", "disagree"} and row.get("reason") for row in review)
    if not review_ok:
        raise ValueError("At least 12 distinct judge assessments must be reviewed")
    baseline = metrics(latest("eval-baseline-eval-*/summary.json"), reviews)
    candidate = metrics(latest("eval-candidate-eval-*/summary.json"), reviews)
    before, after = baseline["configuration"], candidate["configuration"]
    for key in before:
        if key not in {"name", "retrieval_k", "config_hash"} and before[key] != after[key]:
            raise ValueError("Uncontrolled configuration difference: " + key)
    measurements = {}
    for name in ("baseline", "candidate"):
        for concurrency in (1, 4, 8):
            data = json.loads(latest(f"load-{name}-{concurrency}-*.json").read_text())
            summary = data["summary"]
            check_configuration([row["request"] for row in data["warmup"] + data["requests"]
                                 if row.get("request")], summary["configuration"])
            if summary["requests"] != 30:
                raise ValueError("Each load level requires 30 requests")
            if summary["configuration"] != (before if name == "baseline" else after):
                raise ValueError("Load and evaluation configurations differ")
            measurements[name, concurrency] = summary
    base_load, cand_load = measurements["baseline", 4], measurements["candidate", 4]
    latency_ok = cand_load["successes"] == 30 and all(row["p95_ttft_seconds"] is not None for row in (base_load, cand_load))
    if latency_ok:
        latency_ok = (cand_load["p95_ttft_seconds"] <= 15 and cand_load["p95_total_seconds"] <= 30
                      and cand_load["p95_ttft_seconds"] <= 1.2 * base_load["p95_ttft_seconds"]
                      and cand_load["p95_total_seconds"] <= 1.2 * base_load["p95_total_seconds"])
    accepted = (candidate["critical_ok"] and candidate["success_rate"] >= max(0.85, baseline["success_rate"])
                and candidate["support_rate"] is not None and candidate["support_rate"] >= 0.9 and latency_ok and review_ok)
    result = {"baseline": baseline, "candidate": candidate, "latency_ok": latency_ok,
              "judge_review_ok": review_ok, "accepted": accepted}
    (ROOT / "reports/results/release.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.deploy:
        if not accepted:
            raise SystemExit("Candidate did not pass the release criteria")
        Client().admin("POST", "/admin/config/candidate")
    raise SystemExit(0 if accepted else 1)


if __name__ == "__main__":
    main()
