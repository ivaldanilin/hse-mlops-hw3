import asyncio
import json
import os
import time
import uuid
from functools import lru_cache

import httpx
from transformers import AutoTokenizer

from .settings import configuration


class LimitReached(Exception):
    pass


@lru_cache(maxsize=1)
def tokenizer():
    config = configuration("baseline")
    return AutoTokenizer.from_pretrained(config["model"], revision=config["model_revision"])


def token_count(messages, tools=None):
    return len(tokenizer().apply_chat_template(messages, tools=tools, tokenize=True,
                                               add_generation_prompt=True, enable_thinking=False))


def retry_delay(response, attempt):
    try:
        return min(float(response.headers.get("Retry-After", 0.25 * 2 ** attempt)), 5)
    except ValueError:
        return 0.25 * 2 ** attempt


class LLM:
    def __init__(self, config, recorder):
        self.config, self.recorder = config, recorder
        self.reserved_input = 0
        self.reserved_output = 0
        self.base_url = os.environ["LLM_BASE_URL"].rstrip("/")
        self.headers = {"Authorization": "Bearer " + os.environ.get("LLM_API_KEY", "EMPTY")}

    def reserve(self, messages, max_tokens, tools=None):
        count = token_count(messages, tools)
        cfg, metrics = self.config, self.recorder.metrics
        checks = {
            "llm_calls": metrics["llm_calls"] >= cfg["max_llm_calls"],
            "context_tokens": count > cfg["max_input_tokens"],
            "total_input_tokens": self.reserved_input + count > cfg["total_input_tokens"],
            "total_output_tokens": self.reserved_output + max_tokens > cfg["total_output_tokens"],
        }
        for name, reached in checks.items():
            if reached:
                metrics["limit"] = name
                raise LimitReached(name)
        metrics["llm_calls"] += 1
        self.reserved_input += count
        self.reserved_output += max_tokens
        metrics["reserved_input_tokens"] = self.reserved_input
        metrics["reserved_output_tokens"] = self.reserved_output
        return count

    def account(self, usage, reserved):
        if usage is None:
            self.recorder.metrics["usage_complete"] = False
            return
        self.recorder.metrics["input_tokens"] += usage["prompt_tokens"]
        self.recorder.metrics["output_tokens"] += usage["completion_tokens"]
        self.reserved_output -= max(0, reserved - usage["completion_tokens"])
        self.recorder.metrics["reserved_output_tokens"] = self.reserved_output
        input_price, output_price = self.config["price_per_million_input"], self.config["price_per_million_output"]
        cost = None if input_price is None or output_price is None else (
            usage["prompt_tokens"] * input_price + usage["completion_tokens"] * output_price) / 1_000_000
        self.recorder.metrics["estimated_cost"] = None if cost is None else self.recorder.metrics.get("estimated_cost", 0) + cost
        self.recorder.event("llm.usage", **usage, estimated_cost=cost, cost_note=self.config["cost_note"])

    def payload(self, messages, max_tokens, stream=False):
        body = {"model": self.config["model"], "messages": messages, "temperature": self.config["temperature"],
                "seed": self.config["seed"], "max_tokens": max_tokens, "stream": stream,
                "chat_template_kwargs": {"enable_thinking": False}}
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    async def plan(self, messages, tools):
        cfg, rec = self.config, self.recorder
        messages = [dict(messages[0], content=messages[0]["content"] +
                    "\nReturn JSON with tool and arguments. Use tool=finish only when all required actions are done. "
                    "Available tools: " + json.dumps(tools, ensure_ascii=False))] + messages[1:]
        definitions, choices = {}, []
        functions = [tool["function"] for tool in tools] + [{"name": "finish", "parameters": {
            "type": "object", "properties": {}, "additionalProperties": False}}]
        for function in functions:
            parameters = dict(function["parameters"])
            definitions.update(parameters.pop("$defs", {}))
            choices.append({"type": "object", "properties": {
                "tool": {"type": "string", "enum": [function["name"]]}, "arguments": parameters},
                "required": ["tool", "arguments"], "additionalProperties": False})
        schema = {"type": "object", "anyOf": choices, "$defs": definitions}
        body = self.payload(messages, cfg["planner_tokens"])
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "action", "strict": True, "schema": schema}}
        async with httpx.AsyncClient(timeout=cfg["call_timeout_seconds"]) as client:
            for attempt in range(cfg["max_retries"] + 1):
                count = self.reserve(messages, cfg["planner_tokens"])
                with rec.span("llm.plan", model=cfg["model"], messages=messages, tools=tools,
                              input_token_estimate=count, max_tokens=cfg["planner_tokens"], attempt=attempt,
                              temperature=cfg["temperature"], seed=cfg["seed"], prompt_version=cfg["prompt"]):
                    accounted = False
                    try:
                        response = await client.post(self.base_url + "/chat/completions", headers=self.headers, json=body)
                        response.raise_for_status()
                        result = response.json()
                        self.account(result.get("usage"), cfg["planner_tokens"])
                        accounted = result.get("usage") is not None
                        choice = result["choices"][0]
                        if choice.get("finish_reason") == "length":
                            raise LimitReached("planner_output_tokens")
                        decision = json.loads(choice["message"]["content"])
                        calls = [] if decision["tool"] == "finish" else [{
                            "id": "call-" + uuid.uuid4().hex, "type": "function",
                            "function": {"name": decision["tool"], "arguments": json.dumps(decision["arguments"], ensure_ascii=False)}}]
                        message = {"role": "assistant", "content": None, "tool_calls": calls}
                        rec.event("llm.plan.result", message=message, decision=decision, ttft_seconds=None,
                                  ttft_note="Non-streaming planning call")
                        return message
                    except (httpx.TransportError, httpx.HTTPStatusError) as error:
                        retryable = isinstance(error, httpx.TransportError) or error.response.status_code == 429 or error.response.status_code >= 500
                        rec.metrics["usage_complete"] = False
                        if not retryable or attempt == cfg["max_retries"]:
                            raise
                        delay = retry_delay(error.response, attempt) if isinstance(error, httpx.HTTPStatusError) else 0.25 * 2 ** attempt
                        rec.metrics["retries"] += 1
                        rec.event("llm.retry", error=type(error).__name__, delay=delay,
                                  http_status=error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None)
                        await asyncio.sleep(delay)
                    finally:
                        if not accounted:
                            rec.metrics["usage_complete"] = False

    async def stream(self, messages):
        cfg, rec = self.config, self.recorder
        body = self.payload(messages, cfg["answer_tokens"], stream=True)
        async with httpx.AsyncClient(timeout=cfg["call_timeout_seconds"]) as client:
            for attempt in range(cfg["max_retries"] + 1):
                count = self.reserve(messages, cfg["answer_tokens"])
                emitted, usage, finish = False, None, None
                start, first_text = time.perf_counter(), None
                with rec.span("llm.answer", model=cfg["model"], messages=messages, input_token_estimate=count,
                              max_tokens=cfg["answer_tokens"], attempt=attempt,
                              temperature=cfg["temperature"], seed=cfg["seed"], prompt_version=cfg["answer_prompt"]):
                    accounted = False
                    try:
                        async with client.stream("POST", self.base_url + "/chat/completions", headers=self.headers, json=body) as response:
                            response.raise_for_status()
                            async for line in response.aiter_lines():
                                if not line.startswith("data: "):
                                    continue
                                if line == "data: [DONE]":
                                    break
                                chunk = json.loads(line[6:])
                                if chunk.get("usage"):
                                    usage = chunk["usage"]
                                for choice in chunk.get("choices", []):
                                    finish = choice.get("finish_reason") or finish
                                    text = choice.get("delta", {}).get("content") or ""
                                    if text and (text.strip() or emitted):
                                        if first_text is None:
                                            first_text = time.perf_counter() - start
                                        emitted = True
                                        yield text
                        self.account(usage, cfg["answer_tokens"])
                        accounted = usage is not None
                        rec.event("llm.answer.result", ttft_seconds=first_text, finish_reason=finish)
                        if finish == "length":
                            raise LimitReached("answer_output_tokens")
                        if not emitted or finish is None:
                            raise ValueError("Incomplete or empty model response")
                        return
                    except (httpx.TransportError, httpx.HTTPStatusError) as error:
                        rec.metrics["usage_complete"] = False
                        retryable = isinstance(error, httpx.TransportError) or error.response.status_code == 429 or error.response.status_code >= 500
                        if emitted or not retryable or attempt == cfg["max_retries"]:
                            raise
                        rec.metrics["retries"] += 1
                        delay = retry_delay(error.response, attempt) if isinstance(error, httpx.HTTPStatusError) else 0.25 * 2 ** attempt
                        rec.event("llm.retry", error=type(error).__name__, delay=delay,
                                  http_status=error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None)
                        await asyncio.sleep(delay)
                    finally:
                        if not accounted:
                            rec.metrics["usage_complete"] = False
