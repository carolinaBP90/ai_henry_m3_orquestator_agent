from __future__ import annotations

from abc import ABC
from pathlib import Path
from typing import Any

from langchain.chains import RetrievalQA
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import Settings
from src.observability import TraceResources


class DomainRAGAgent(ABC):
    def __init__(
        self,
        *,
        settings: Settings,
        llm: BaseChatModel,
        embeddings: OpenAIEmbeddings,
        domain_label: str,
        domain_dir_name: str,
        system_prompt: str,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.embeddings = embeddings
        self.domain_label = domain_label
        self.domain_dir_name = domain_dir_name
        self.system_prompt = system_prompt
        self._vectorstore: FAISS | None = None

    @property
    def documents_path(self) -> Path:
        return self.settings.data_dir / self.domain_dir_name

    @property
    def vectorstore_path(self) -> Path:
        return self.settings.vectorstore_dir / self.domain_dir_name

    def load_documents(self) -> list[Document]:
        loader = DirectoryLoader(
            str(self.documents_path),
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=False,
        )
        return loader.load()

    def split_documents(self, documents: list[Document]) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        chunks = splitter.split_documents(documents)
        for chunk_id, chunk in enumerate(chunks, start=1):
            source_name = Path(chunk.metadata.get("source", "unknown")).name
            chunk.metadata["domain"] = self.domain_label
            chunk.metadata["chunk_id"] = chunk_id
            chunk.metadata["source_name"] = source_name
        return chunks

    def build_vectorstore(self, force_rebuild: bool = False) -> dict[str, Any]:
        self.vectorstore_path.mkdir(parents=True, exist_ok=True)
        index_path = self.vectorstore_path / "index.faiss"

        if not force_rebuild and index_path.exists():
            self._vectorstore = FAISS.load_local(
                str(self.vectorstore_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            return {
                "domain": self.domain_label,
                "status": "loaded",
                "vectorstore_path": str(self.vectorstore_path),
            }

        documents = self.load_documents()
        chunks = self.split_documents(documents)
        if len(chunks) < 50:
            raise ValueError(
                f"Domain {self.domain_label} generated {len(chunks)} chunks. At least 50 are required."
            )

        self._vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self._vectorstore.save_local(str(self.vectorstore_path))
        return {
            "domain": self.domain_label,
            "status": "rebuilt",
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "vectorstore_path": str(self.vectorstore_path),
        }

    def ensure_vectorstore(self) -> FAISS:
        if self._vectorstore is not None:
            return self._vectorstore
        result = self.build_vectorstore(force_rebuild=False)
        if self._vectorstore is None:
            raise RuntimeError(f"Vectorstore for {self.domain_label} is not available: {result}")
        return self._vectorstore

    def build_qa_chain(self) -> RetrievalQA:
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=(
                f"You are the specialized {self.domain_label} support agent for an enterprise service desk. "
                f"{self.system_prompt} Answer only from the provided context. If the answer is partially "
                "available, be explicit about assumptions and missing information. Use concise operational "
                "language and include recommended next actions when helpful.\n\n"
                "Context:\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer:"
            ),
        )
        return RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.ensure_vectorstore().as_retriever(search_kwargs={"k": self.settings.top_k}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt},
        )

    def answer(self, question: str, trace_resources: TraceResources) -> dict[str, Any]:
        qa_chain = self.build_qa_chain()
        result = qa_chain.invoke(
            {"query": question},
            config=trace_resources.langchain_config(run_name=f"{self.domain_label.lower()}-rag-agent"),
        )
        source_documents: list[Document] = result.get("source_documents", [])
        return {
            "agent": f"{self.domain_label} Agent",
            "domain": self.domain_label,
            "answer": result["result"],
            "sources": self._serialize_sources(source_documents),
            "source_documents": source_documents,
        }

    def _serialize_sources(self, source_documents: list[Document]) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        for rank, document in enumerate(source_documents, start=1):
            sources.append(
                {
                    "rank": rank,
                    "domain": self.domain_label,
                    "source": document.metadata.get("source_name", "unknown"),
                    "chunk_id": document.metadata.get("chunk_id"),
                    "content_preview": document.page_content[:220].strip(),
                }
            )
        return sources
