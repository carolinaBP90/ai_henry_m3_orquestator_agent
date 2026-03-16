from __future__ import annotations

import argparse
import json
from uuid import uuid4

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.agents.evaluator import EvaluatorAgent
from src.agents.finance_agent import FinanceAgent
from src.agents.hr_agent import HRAgent
from src.agents.orchestrator import OrchestratorAgent
from src.agents.tech_agent import TechSupportAgent
from src.config import Settings, get_settings
from src.observability import create_trace_resources, flush_langfuse, start_root_observation


class MultiAgentRAGSystem:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.validate()
        self.settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)

        self.llm = ChatOpenAI(
            model=self.settings.openai_model,
            temperature=self.settings.temperature,
        )
        self.embeddings = OpenAIEmbeddings(model=self.settings.embedding_model)

        self.hr_agent = HRAgent(settings=self.settings, llm=self.llm, embeddings=self.embeddings)
        self.tech_agent = TechSupportAgent(
            settings=self.settings,
            llm=self.llm,
            embeddings=self.embeddings,
        )
        self.finance_agent = FinanceAgent(
            settings=self.settings,
            llm=self.llm,
            embeddings=self.embeddings,
        )
        self.orchestrator = OrchestratorAgent(
            llm=self.llm,
            hr_agent=self.hr_agent,
            tech_agent=self.tech_agent,
            finance_agent=self.finance_agent,
        )
        self.evaluator = EvaluatorAgent(llm=self.llm, settings=self.settings)

    def build_vectorstores(self, force_rebuild: bool = False) -> dict[str, dict[str, str]]:
        return {
            "HR": self.hr_agent.build_vectorstore(force_rebuild=force_rebuild),
            "IT": self.tech_agent.build_vectorstore(force_rebuild=force_rebuild),
            "FINANCE": self.finance_agent.build_vectorstore(force_rebuild=force_rebuild),
        }

    def ask(self, question: str, *, user_id: str = "cli-user", session_id: str | None = None):
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        request_session_id = session_id or str(uuid4())
        trace_resources = create_trace_resources(
            self.settings,
            session_id=request_session_id,
            user_id=user_id,
            tags=["multi-agent-rag", "langchain", "rag-routing"],
        )

        with start_root_observation(self.settings, "multi-agent-rag-request") as root_span:
            if root_span is not None:
                root_span.update(
                    input={
                        "question": question,
                        "user_id": user_id,
                        "session_id": request_session_id,
                    }
                )

            routed = self.orchestrator.route(question, trace_resources)
            evaluation = self.evaluator.evaluate(
                question=question,
                intent=routed["intent"],
                answer=routed["answer"],
                sources=routed["sources"],
                trace_resources=trace_resources,
            )

            response = {
                "user_question": question,
                "classified_intent": routed["intent"],
                "selected_agent": routed["agent"],
                "system_answer": routed["answer"],
                "chunks_related": routed["sources"],
                "evaluation": evaluation,
                "session_id": request_session_id,
                "trace_id": trace_resources.trace_id,
            }

            if root_span is not None:
                root_span.update(output=response)

        flush_langfuse(self.settings)
        return response


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-agent orchestration with RAG and Langfuse")
    parser.add_argument("--question", type=str, help="User question to route through the system")
    parser.add_argument(
        "--build-indexes",
        action="store_true",
        help="Build vector stores for HR, IT, and FINANCE before querying",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuilding vector stores even when saved indexes already exist",
    )
    parser.add_argument("--user-id", type=str, default="cli-user")
    parser.add_argument("--session-id", type=str, default=None)
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    system = MultiAgentRAGSystem()

    if args.build_indexes:
        build_result = system.build_vectorstores(force_rebuild=args.force_rebuild)
        print(json.dumps({"build_result": build_result}, indent=2))
        if not args.question:
            return

    if args.question:
        result = system.ask(
            args.question,
            user_id=args.user_id,
            session_id=args.session_id,
        )
    else:
        sample_queries = [
            "How do I request parental leave?",
            "My laptop cannot connect to the company VPN after the latest update.",
            "When are employee expense reimbursements paid out?",
        ]
        result = [system.ask(query, user_id=args.user_id, session_id=args.session_id) for query in sample_queries]

    print(json.dumps(result, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
