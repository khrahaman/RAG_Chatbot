"""The retrieval-augmented generation pipeline: ingest -> index -> retrieve -> answer."""

from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import LLM
from llama_index.core.node_parser import SentenceSplitter

from rag_chatbot.config import Config

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md"]


@dataclass
class Source:
    file_name: str
    page: str | None
    score: float | None
    text: str


@dataclass
class Answer:
    text: str
    sources: list[Source]
    seconds: float


class RAGPipeline:
    """Holds one LLM, one embedding model and one vector index.

    The LLM and embedding model are injectable so the pipeline can be tested
    with lightweight mocks instead of multi-GB model downloads. The LLM is optional:
    indexing only needs the embedding model, so it can run before (or without) loading an LLM.
    """

    def __init__(self, config: Config, embed_model: BaseEmbedding, llm: LLM | None = None) -> None:
        self.config = config
        self.embed_model = embed_model
        self.llm = llm
        self.index: VectorStoreIndex | None = None
        self.splitter = SentenceSplitter(
            chunk_size=config.retrieval.chunk_size,
            chunk_overlap=config.retrieval.chunk_overlap,
        )

    # ---- indexing -------------------------------------------------------------

    def build_index(self, inputs: Iterable[str | Path] | None = None, persist: bool = True) -> int:
        """Index a list of files, or every supported file in `data_dir`. Returns the document count."""
        if inputs:
            reader = SimpleDirectoryReader(input_files=[str(p) for p in inputs])
        else:
            reader = SimpleDirectoryReader(
                input_dir=str(self.config.data_dir),
                required_exts=SUPPORTED_EXTENSIONS,
                recursive=True,
            )
        documents = reader.load_data()
        logger.info("Indexing %d document sections", len(documents))
        self.index = VectorStoreIndex.from_documents(
            documents,
            embed_model=self.embed_model,
            transformations=[self.splitter],
            show_progress=True,
        )

        if persist:
            storage = self.config.storage_dir
            if storage.exists():
                shutil.rmtree(storage)
            self.index.storage_context.persist(persist_dir=str(storage))
            logger.info("Saved index to %s", storage)
        return len(documents)

    def load_index(self) -> bool:
        """Load a previously saved index. Returns False when there is none."""
        storage = self.config.storage_dir
        if not (storage / "docstore.json").exists():
            return False
        context = StorageContext.from_defaults(persist_dir=str(storage))
        self.index = load_index_from_storage(context, embed_model=self.embed_model)
        logger.info("Loaded index from %s", storage)
        return True

    def load_or_build_index(self) -> None:
        if not self.load_index():
            self.build_index()

    # ---- querying -------------------------------------------------------------

    def query(self, question: str) -> Answer:
        if self.index is None:
            raise RuntimeError("No index loaded. Call build_index() or load_index() first.")
        if self.llm is None:
            raise RuntimeError("No LLM loaded. Set pipeline.llm before querying.")

        engine = self.index.as_query_engine(
            llm=self.llm, similarity_top_k=self.config.retrieval.similarity_top_k
        )
        start = time.perf_counter()
        response = engine.query(question)
        elapsed = time.perf_counter() - start

        sources = [
            Source(
                file_name=node.metadata.get("file_name", "unknown"),
                page=node.metadata.get("page_label"),
                score=node.score,
                text=node.get_content().strip(),
            )
            for node in response.source_nodes
        ]
        return Answer(text=str(response).strip(), sources=sources, seconds=elapsed)
