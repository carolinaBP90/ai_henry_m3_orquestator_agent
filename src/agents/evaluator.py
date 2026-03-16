from __future__ import annotations

from typing import Any

from langfuse import get_client
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from src.config import Settings
from src.observability import TraceResources


class EvaluationResult(BaseModel):
    relevance: float = Field(ge=1, le=10)
    accuracy: float = Field(ge=1, le=10)
    completeness: float = Field(ge=1, le=10)
    overall: float = Field(ge=1, le=10)
    rationale: str


class EvaluatorAgent:
    def __init__(self, *, llm: ChatOpenAI, settings: Settings) -> None:
        self.settings = settings
        self.chain = self._build_chain(llm)

    def _build_chain(self, llm: ChatOpenAI):
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a strict QA evaluator for enterprise support responses. "
                    "Score from 1 to 10 on relevance, accuracy, and completeness. "
                    "Then provide an overall score and a short rationale.",
                ),
                (
                    "human",
                    "Original query: {question}\n"
                    "Predicted intent: {intent}\n"
                    "Generated answer: {answer}\n"
                    "Retrieved evidence: {sources}\n\n"
                    "Return numeric scores only within the schema.",
                ),
            ]
        )
        return prompt | llm.with_structured_output(EvaluationResult)

    def evaluate(
        self,
        *,
        question: str,
        intent: str,
        answer: str,
        sources: list[dict[str, Any]],
        trace_resources: TraceResources,
    ) -> dict[str, Any]:
        evidence = "\n".join(
            f"- rank={item['rank']} source={item['source']} preview={item['content_preview']}"
            for item in sources
        )
        result = self.chain.invoke(
            {
                "question": question,
                "intent": intent,
                "answer": answer,
                "sources": evidence,
            },
            config=trace_resources.langchain_config(run_name="response-evaluator"),
        )
        payload = result.model_dump()
        self._log_scores(payload, trace_resources.trace_id)
        return payload

    def _log_scores(self, payload: dict[str, Any], trace_id: str | None) -> None:
        if not trace_id or not self.settings.langfuse_enabled:
            return

        langfuse = get_client()
        for metric in ("relevance", "accuracy", "completeness", "overall"):
            langfuse.create_score(
                trace_id=trace_id,
                name=f"quality_{metric}",
                value=float(payload[metric]),
                data_type="NUMERIC",
                comment=payload["rationale"] if metric == "overall" else f"{metric} evaluation",
                score_id=f"{trace_id}-{metric}",
            )
