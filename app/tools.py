import asyncio
import os

import httpx

from .contracts import AccountOutput, StatusOutput, TicketOutput
from .llm import retry_delay


async def domain_call(user, method, path, config, recorder, body=None, idempotency_key=None):
    headers = {"Authorization": "Bearer " + user.token}
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    async with httpx.AsyncClient(base_url=os.environ["DOMAIN_URL"], timeout=config["tool_timeout_seconds"]) as client:
        for attempt in range(config["max_retries"] + 1):
            with recorder.span("http.domain", method=method, path=path, payload=body, attempt=attempt):
                try:
                    response = await client.request(method, path, headers=headers, json=body)
                    response.raise_for_status()
                    result = response.json()
                    schema = AccountOutput if path == "/account" else StatusOutput if path.startswith("/status/") else TicketOutput
                    result = schema.model_validate(result).model_dump(mode="json")
                    if "tenant_id" in result and result["tenant_id"] != user.tenant_id:
                        raise ValueError("Tool returned a different organization")
                    if "user_id" in result and result["user_id"] != user.user_id and (user.role != "operator" or method == "POST"):
                        raise ValueError("Tool returned an unauthorized owner")
                    recorder.event("http.domain.result", status=response.status_code, result=result)
                    return result
                except (httpx.TransportError, httpx.HTTPStatusError) as error:
                    retryable = isinstance(error, httpx.TransportError) or error.response.status_code == 429 or error.response.status_code >= 500
                    if not retryable or attempt == config["max_retries"]:
                        raise
                    if method != "GET" and idempotency_key is None:
                        raise
                    delay = retry_delay(error.response, attempt) if isinstance(error, httpx.HTTPStatusError) else 0.25 * 2 ** attempt
                    recorder.metrics["retries"] += 1
                    recorder.event("http.domain.retry", error=type(error).__name__, delay=delay)
                    await asyncio.sleep(delay)
