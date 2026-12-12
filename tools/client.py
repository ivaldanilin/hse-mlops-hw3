import argparse
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def settings():
    return dict(line.split("=", 1) for line in (ROOT / ".env").read_text().splitlines() if "=" in line)


class Client:
    def __init__(self, token=None):
        self.env = settings()
        self.base = "http://127.0.0.1:" + self.env.get("APP_PORT", "8083")
        self.token = token

    def request(self, method, path, body=None, token=None):
        auth = self.token if token is None else token
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + auth
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        return urllib.request.Request(self.base + path, data=data, headers=headers, method=method)

    def call(self, method, path, body=None, token=None):
        with urllib.request.urlopen(self.request(method, path, body, token), timeout=180) as response:
            data = response.read()
            return json.loads(data) if data else None

    def admin(self, method, path, body=None):
        return self.call(method, path, body, self.env["ADMIN_TOKEN"])

    def message(self, conversation, text, key=None, display=False):
        started, first_text = time.perf_counter(), None
        body = {"conversation_id": conversation, "text": text, "idempotency_key": key or uuid.uuid4().hex}
        events, answer, event_type = [], [], None
        with urllib.request.urlopen(self.request("POST", "/messages", body), timeout=180) as response:
            for raw in response:
                line = raw.decode().strip()
                if line.startswith("event: "):
                    event_type = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    events.append({"event": event_type, "data": data})
                    if event_type == "text":
                        if first_text is None and data["text"].strip():
                            first_text = time.perf_counter() - started
                        answer.append(data["text"])
                        if display:
                            print(data["text"], end="", flush=True)
        if display:
            print()
        request_id = next((e["data"]["request_id"] for e in events if "request_id" in e["data"]), None)
        state = events[-1]["data"].get("state", "error") if events else "error"
        return {"request_id": request_id, "answer": "".join(answer), "state": state, "events": events,
                "ttft_seconds": first_text, "total_seconds": time.perf_counter() - started, "body": body}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["health", "chat", "memories", "remember", "forget", "proposals", "confirm", "deploy"])
    parser.add_argument("args", nargs="*")
    parser.add_argument("--conversation")
    parser.add_argument("--hash", dest="payload_hash")
    args = parser.parse_args()
    client = Client()
    if args.command == "health":
        result = client.call("GET", "/health")
    elif args.command == "deploy":
        result = client.admin("POST", "/admin/config/" + args.args[0])
    else:
        user, *values = args.args
        client.token = client.env[user.upper() + "_TOKEN"]
        if args.command == "chat":
            conversation = args.conversation or client.call("POST", "/conversations")["conversation_id"]
            print("conversation_id:", conversation)
            result = client.message(conversation, " ".join(values), display=True)
            result = {k: result[k] for k in ("request_id", "state", "ttft_seconds", "total_seconds")}
        elif args.command == "memories":
            result = client.call("GET", "/memories")
        elif args.command in {"remember", "forget"}:
            result = client.call("PUT" if args.command == "remember" else "DELETE", "/memories/" + values[0],
                                 {"value": " ".join(values[1:])} if args.command == "remember" else None)
        elif args.command == "proposals":
            result = client.call("GET", "/proposals/" + values[0])
        else:
            if not args.payload_hash:
                parser.error("confirm requires --hash from the reviewed proposal")
            result = client.call("POST", "/confirm", {"proposal_id": values[0], "payload_hash": args.payload_hash,
                                                       "idempotency_key": values[1] if len(values) > 1 else uuid.uuid4().hex})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "health" and not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
