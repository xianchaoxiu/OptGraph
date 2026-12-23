"""Capture API usage and timing for each problem during revision runs."""

from contextvars import ContextVar
from time import perf_counter


CURRENT_CALLS = ContextVar("model_calls", default=None)


def timed_call(stage, call):
    events = CURRENT_CALLS.get()
    if events is None:
        return call()

    started = perf_counter()
    event = {"stage": stage, "status": "error", "usage": None}
    try:
        response = call()
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            raw = (getattr(response, "response_metadata", None) or {}).get("token_usage")
            if isinstance(raw, dict):
                usage = {
                    "input_tokens": raw.get("prompt_tokens"),
                    "output_tokens": raw.get("completion_tokens"),
                    "total_tokens": raw.get("total_tokens"),
                }
        event.update(status="ok", usage=usage)
        return response
    finally:
        event["seconds"] = round(perf_counter() - started, 6)
        events.append(event)

