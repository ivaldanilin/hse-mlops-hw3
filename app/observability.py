import json
import os
import time
from contextlib import contextmanager
from copy import deepcopy

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

provider = TracerProvider(resource=Resource.create({"service.name": "nimbusdesk"}),
                          span_limits=SpanLimits(max_attribute_length=65536))
if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(), schedule_delay_millis=1000))
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("nimbusdesk")


class Recorder:
    def __init__(self, request_id):
        self.request_id = str(request_id)
        self.started = time.perf_counter()
        self.events = []
        self.metrics = {"llm_calls": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
                        "retries": 0, "ttft_seconds": None, "limit": None, "usage_complete": True}

    def event(self, name, **data):
        event = {"name": name, "elapsed_seconds": time.perf_counter() - self.started, **deepcopy(data)}
        self.events.append(event)
        trace.get_current_span().add_event(name, {"data": json.dumps(data, ensure_ascii=False, default=str)})

    @contextmanager
    def span(self, name, **data):
        start = time.perf_counter()
        with tracer.start_as_current_span(name) as span:
            span.set_attribute("request_id", self.request_id)
            for key, value in data.items():
                span.set_attribute(key, json.dumps(value, ensure_ascii=False, default=str))
            self.event(name + ".start", **data)
            try:
                yield span
            except BaseException as error:
                span.set_attribute("error.type", type(error).__name__)
                raise
            finally:
                self.event(name + ".end", seconds=time.perf_counter() - start)

    def first_text(self):
        if self.metrics["ttft_seconds"] is None:
            self.metrics["ttft_seconds"] = time.perf_counter() - self.started
            self.event("stream.first_text", ttft_seconds=self.metrics["ttft_seconds"])

    def finish(self, status):
        self.metrics["total_seconds"] = time.perf_counter() - self.started
        self.metrics["status"] = status
        return self.metrics
