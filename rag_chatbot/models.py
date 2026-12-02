"""Loading the local LLM and the embedding model."""

from __future__ import annotations

import logging

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import LLM

from rag_chatbot.config import Config
from rag_chatbot.prompts import build_formatters

logger = logging.getLogger(__name__)


def load_llm(config: Config, model_key: str | None = None) -> LLM:
    """Download (once, cached) and load a quantized GGUF model with llama.cpp."""
    from huggingface_hub import hf_hub_download
    from llama_index.llms.llama_cpp import LlamaCPP

    spec = config.model(model_key)
    logger.info("Loading %s from %s/%s", spec.label, spec.repo_id, spec.filename)
    model_path = hf_hub_download(repo_id=spec.repo_id, filename=spec.filename)

    messages_to_prompt, completion_to_prompt = build_formatters(
        spec.prompt_format, config.system_prompt
    )
    return LlamaCPP(
        model_path=model_path,
        temperature=config.llm.temperature,
        max_new_tokens=config.llm.max_new_tokens,
        context_window=config.llm.context_window,
        model_kwargs={"n_gpu_layers": config.llm.n_gpu_layers},
        messages_to_prompt=messages_to_prompt,
        completion_to_prompt=completion_to_prompt,
        verbose=False,
    )


def resolve_device(device: str) -> str:
    """'auto' -> 'cuda' when PyTorch can see a GPU, otherwise 'cpu'."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_embedding(config: Config) -> BaseEmbedding:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    device = resolve_device(config.embedding.device)
    logger.info("Loading embedding model %s on %s", config.embedding.model_name, device)
    return HuggingFaceEmbedding(
        model_name=config.embedding.model_name,
        device=device,
        embed_batch_size=config.embedding.batch_size,
    )
