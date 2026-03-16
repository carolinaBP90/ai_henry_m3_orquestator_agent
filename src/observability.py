from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from langfuse import get_client
from langfuse.langchain import CallbackHandler

from src.config import Settings


@dataclass(slots=True)
class TraceResources:
    settings: Settings
    session_id: str
    user_id: str
    tags: list[str]
    handler: CallbackHandler | None

    @property
    def callbacks(self) -> list[CallbackHandler]:
        return [self.handler] if self.handler is not None else []

    @property
    def trace_id(self) -> str | None:
        return self.handler.last_trace_id if self.handler is not None else None

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "langfuse_session_id": self.session_id,
            "langfuse_user_id": self.user_id,
            "langfuse_tags": self.tags,
        }

    def langchain_config(self, run_name: str | None = None) -> dict[str, Any]:
        config: dict[str, Any] = {"metadata": self.metadata}
        if run_name:
            config["run_name"] = run_name
        if self.callbacks:
            config["callbacks"] = self.callbacks
        return config


def create_trace_resources(
    settings: Settings,
    *,
    session_id: str,
    user_id: str,
    tags: list[str] | None = None,
) -> TraceResources:
    handler = CallbackHandler() if settings.langfuse_enabled else None
    return TraceResources(
        settings=settings,
        session_id=session_id,
        user_id=user_id,
        tags=tags or ["multi-agent-rag"],
        handler=handler,
    )


def start_root_observation(settings: Settings, name: str):
    if not settings.langfuse_enabled:
        return nullcontext(None)
    return get_client().start_as_current_observation(as_type="span", name=name)


def flush_langfuse(settings: Settings) -> None:
    if settings.langfuse_enabled:
        get_client().flush()
