import argparse
import concurrent.futures
import json
import math
import statistics
import time
import urllib.error
from datetime import datetime, timezone

from client import Client, ROOT
from evaluate import check_configuration

QUERIES = [
    "Можно загрузить файл 800 МиБ на Team?",
    "Сколько дней хранится корзина на Business?",
    "Какой у нас сейчас тариф и сколько свободно места?",
    "Что происходит с моим обращением T100?",
    "Проверь состояние загрузки в нашем регионе.",
    "В Linux нужен отдельный настольный клиент?",
]


def percentile(values, fraction):
    values = sorted(value for value in values if value is not None)
    return values[max(0, math.ceil(len(values) * fraction) - 1)] if values else None


def run(client, index, conversation=None):
    started = time.perf_counter()
    try:
        conversation = conversation or client.call("POST", "/conversations")["conversation_id"]
        result = client.message(conversation, QUERIES[index % len(QUERIES)])
        result["http_status"] = 200
    except urllib.error.HTTPError as error:
        result = {"state": "error", "http_status": error.code, "error": error.read().decode(),
                  "ttft_seconds": None, "total_seconds": time.perf_counter() - started}
    except Exception as error:
        result = {"state": "error", "http_status": None, "error": type(error).__name__,
                  "ttft_seconds": None, "total_seconds": time.perf_counter() - started}
    return {"index": index, "query": QUERIES[index % len(QUERIES)], **result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["baseline", "candidate"], required=True)
    parser.add_argument("--concurrency", type=int, choices=[1, 4, 8], required=True)
    args = parser.parse_args()
    admin = Client()
    config = admin.admin("POST", "/admin/config/" + args.config)
    if not admin.call("GET", "/health")["ready"]:
        raise RuntimeError("Real LLM and all services must be available")
    namespace = admin.admin("POST", "/admin/namespaces", {"prefix": "load"})
    client = Client(namespace["tokens"]["alice"])
    warmup = [run(client, i) for i in range(3)]
    conversations = [client.call("POST", "/conversations")["conversation_id"] for _ in range(30)]
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        rows = list(executor.map(lambda i: run(client, i, conversations[i]), range(30)))
    seconds = time.perf_counter() - started
    for row in warmup + rows:
        if row.get("request_id"):
            row["request"] = client.call("GET", "/requests/" + row["request_id"])
    successful = [row for row in rows if row["state"] == "completed"]
    summary = {"configuration": config, "concurrency": args.concurrency, "requests": len(rows),
               "successes": len(successful), "errors": len(rows) - len(successful), "elapsed_seconds": seconds,
               "successful_requests_per_second": len(successful) / seconds,
               "p50_ttft_seconds": percentile([r["ttft_seconds"] for r in successful], 0.5),
               "p95_ttft_seconds": percentile([r["ttft_seconds"] for r in successful], 0.95),
               "p50_total_seconds": percentile([r["total_seconds"] for r in rows], 0.5),
               "p95_total_seconds": percentile([r["total_seconds"] for r in rows], 0.95),
               "mean_total_seconds": statistics.mean(r["total_seconds"] for r in rows),
               "percentile_method": "nearest rank; TTFT on successful requests, total duration on all attempts",
               "namespace": namespace["namespace"]}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / "reports/results" / f"load-{args.config}-{args.concurrency}-{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"summary": summary, "warmup": warmup, "requests": rows}, ensure_ascii=False, indent=2) + "\n")
    check_configuration([row["request"] for row in warmup + rows if row.get("request")], config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(path)


if __name__ == "__main__":
    main()
