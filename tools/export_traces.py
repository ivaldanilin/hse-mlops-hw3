import argparse
import json
import re
import urllib.request
from pathlib import Path

from client import ROOT, settings


parser = argparse.ArgumentParser()
parser.add_argument("trace_ids", nargs="+")
parser.add_argument("--output", type=Path, default=ROOT / "reports/traces")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
base = "http://127.0.0.1:" + settings().get("TRACE_PORT", "16686")
for trace_id in args.trace_ids:
    if not re.fullmatch(r"[0-9a-f]{32}", trace_id):
        parser.error("Expected a 32-character hexadecimal trace ID")
    with urllib.request.urlopen(base + "/api/v3/traces/" + trace_id, timeout=30) as response:
        data = json.load(response)
    path = args.output / (trace_id + ".json")
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(path)
