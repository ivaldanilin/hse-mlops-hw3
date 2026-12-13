import json
from pathlib import Path

from . import db

ROOT = Path(__file__).resolve().parent.parent


def configuration(name):
    if name not in {"baseline", "candidate"}:
        raise ValueError("Unknown configuration")
    config = json.loads((ROOT / "config" / f"{name}.json").read_text())
    config["config_hash"] = db.digest(config)
    config["prompt_hash"] = db.digest((ROOT / "config" / f"{config['prompt']}.txt").read_text())
    config["answer_prompt_hash"] = db.digest((ROOT / "config" / f"{config['answer_prompt']}.txt").read_text())
    config["code_hash"] = db.digest({p.name: p.read_text() for p in sorted((ROOT / "app").glob("*.py"))})
    config["corpus_hash"] = db.digest((ROOT / "data/knowledge.jsonl").read_text())
    return config


async def active_configuration():
    current = await db.one("SELECT active_config FROM app.deployment WHERE id=true")
    return configuration(current["active_config"])
