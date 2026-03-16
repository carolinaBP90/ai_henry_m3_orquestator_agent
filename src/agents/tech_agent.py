from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_openai import OpenAIEmbeddings

from src.agents.base_agent import DomainRAGAgent
from src.config import Settings


class TechSupportAgent(DomainRAGAgent):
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
            domain_label="IT",
            domain_dir_name="tech_docs",
            system_prompt=(
                "Resolve questions about identity access, password resets, laptops, VPN, software, "
                "endpoint management, and collaboration tooling."
            ),
        )
