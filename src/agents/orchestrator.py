from __future__ import annotations

from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI

from src.agents.finance_agent import FinanceAgent
from src.agents.hr_agent import HRAgent
from src.agents.tech_agent import TechSupportAgent
from src.observability import TraceResources


class OrchestratorAgent:
    def __init__(
        self,
        *,
        llm: ChatOpenAI,
        hr_agent: HRAgent,
        tech_agent: TechSupportAgent,
        finance_agent: FinanceAgent,
    ) -> None:
        self.llm = llm
        self.hr_agent = hr_agent
        self.tech_agent = tech_agent
        self.finance_agent = finance_agent
        self.classifier_chain = self._build_classifier_chain()
        self.router_chain = self._build_router_chain()
        self.pipeline = RunnablePassthrough.assign(intent=self.classifier_chain) | self.router_chain

    def _build_classifier_chain(self):
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an intent classifier for an enterprise support desk. "
                    "Return only one label: HR, IT, or FINANCE.",
                ),
                (
                    "human",
                    "Classify this customer request into one label.\n\nRequest: {question}",
                ),
            ]
        )
        return prompt | self.llm | StrOutputParser() | RunnableLambda(self._normalize_intent)

    def _build_router_chain(self):
        return RunnableBranch(
            (
                lambda payload: payload["intent"] == "HR",
                RunnableLambda(lambda payload: self._route_payload(payload, self.hr_agent)),
            ),
            (
                lambda payload: payload["intent"] == "IT",
                RunnableLambda(lambda payload: self._route_payload(payload, self.tech_agent)),
            ),
            RunnableLambda(lambda payload: self._route_payload(payload, self.finance_agent)),
        )

    @staticmethod
    def _route_payload(payload: dict[str, Any], agent: Any) -> dict[str, Any]:
        response = agent.answer(payload["question"], payload["trace"])
        response["intent"] = payload["intent"]
        return response

    @staticmethod
    def _normalize_intent(raw_intent: str) -> str:
        normalized = raw_intent.strip().upper()
        if "FINANCE" in normalized or "PAYROLL" in normalized or "REIMBURSE" in normalized:
            return "FINANCE"
        if normalized in {"IT", "TECH", "TECH_SUPPORT", "SUPPORT"} or "PASSWORD" in normalized:
            return "IT"
        if "HR" in normalized or "PEOPLE" in normalized:
            return "HR"
        raise ValueError(f"Unexpected intent label returned by classifier: {raw_intent}")

    def route(self, question: str, trace_resources: TraceResources) -> dict[str, Any]:
        payload = {"question": question, "trace": trace_resources}
        return self.pipeline.invoke(
            payload,
            config=trace_resources.langchain_config(run_name="intent-routing-pipeline"),
        )
