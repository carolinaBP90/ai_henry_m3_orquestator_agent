from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_openai import OpenAIEmbeddings

from src.agents.base_agent import DomainRAGAgent
from src.config import Settings


class HRAgent(DomainRAGAgent):
    def __init__(
        self,
        *,
        settings: Settings,
        llm: BaseChatModel,
        embeddings: OpenAIEmbeddings,
    ) -> None:
        super().__init__(
            settings=settings,
            llm=llm,
            embeddings=embeddings,
            domain_label="HR",
            domain_dir_name="hr_docs",
            system_prompt=(
                "Resolve questions about HR policies, onboarding, performance, benefits, leave, "
                "career development, and people operations."
            ),
        )
