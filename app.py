"""Gradio web UI: upload documents, pick a local LLM, ask questions, see cited sources.

    python app.py            # then open http://127.0.0.1:7860
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time

import gradio as gr

from rag_chatbot.config import load_config
from rag_chatbot.models import load_embedding, load_llm
from rag_chatbot.pipeline import SUPPORTED_EXTENSIONS, Answer, RAGPipeline

logging.basicConfig(level=logging.INFO)

CONFIG = load_config(os.environ.get("RAG_CONFIG"))
EMBED_MODEL = load_embedding(CONFIG)

# The pipeline (embeddings + index) is created once. The LLM is loaded lazily on the first
# question and swapped when the dropdown changes; only one is kept in memory (2-5 GB each).
PIPELINE = RAGPipeline(CONFIG, EMBED_MODEL)
PIPELINE.load_index()
_lock = threading.Lock()
_loaded_model: str | None = None


def _ensure_llm(model_key: str) -> None:
    global _loaded_model
    with _lock:
        if _loaded_model != model_key:
            PIPELINE.llm = None  # release the old model before loading the new one
            gc.collect()
            PIPELINE.llm = load_llm(CONFIG, model_key)
            _loaded_model = model_key


def _format_sources(answer: Answer) -> tuple[str, str]:
    """Short citation list for the chat bubble, full snippets for the side panel."""
    if not answer.sources:
        return "", "_No sources retrieved._"
    cites, details = [], []
    for i, src in enumerate(answer.sources, 1):
        page = f", p. {src.page}" if src.page else ""
        score = f" · relevance {src.score:.2f}" if src.score is not None else ""
        cites.append(f"[{i}] {src.file_name}{page}")
        snippet = src.text if len(src.text) < 600 else src.text[:600] + "…"
        details.append(f"**[{i}] {src.file_name}{page}**{score}\n\n> {snippet.replace(chr(10), ' ')}")
    footer = f"\n\n<sub>Sources: {' · '.join(cites)} — {answer.seconds:.1f}s</sub>"
    return footer, "\n\n---\n\n".join(details)


def index_files(files: list[str] | None, progress=gr.Progress(track_tqdm=True)) -> str:
    if not files:
        return "⚠️ Upload at least one PDF, DOCX, TXT or MD file first."
    start = time.perf_counter()
    count = PIPELINE.build_index(files)  # embeddings only: no LLM needed
    elapsed = time.perf_counter() - start
    return f"✅ Indexed {len(files)} file(s) ({count} sections) in {elapsed:.0f}s. Ask away!"


def respond(message: str, history: list[dict], model_key: str):
    message = (message or "").strip()
    if not message:
        return "", history, gr.update()
    if PIPELINE.index is None:
        reply, sources_md = "Please upload and index some documents first.", ""
    else:
        _ensure_llm(model_key)
        answer = PIPELINE.query(message)
        footer, sources_md = _format_sources(answer)
        reply = answer.text + footer
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    return "", history, sources_md


def _startup_status() -> str:
    if (CONFIG.storage_dir / "docstore.json").exists():
        return f"📚 Using the saved index in `{CONFIG.storage_dir.name}/`. Upload files to replace it."
    return "📂 No documents indexed yet: upload some to begin."


with gr.Blocks(title="RAG Chatbot") as demo:
    gr.Markdown(
        "# 📄 Chat with your documents\n"
        "Private retrieval-augmented generation: your files are embedded locally and answered by an "
        "open-source LLM running on llama.cpp. No data leaves the machine."
    )
    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            model = gr.Dropdown(
                choices=[(spec.label, key) for key, spec in CONFIG.models.items()],
                value=CONFIG.default_model,
                label="Language model",
                info="Loaded on the first question; downloaded once (2–5 GB).",
            )
            files = gr.File(
                file_count="multiple",
                file_types=SUPPORTED_EXTENSIONS,
                type="filepath",
                label="Documents",
            )
            index_btn = gr.Button("Index documents", variant="primary")
            status = gr.Markdown(_startup_status())
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=480, label="Conversation")
            question = gr.Textbox(
                placeholder="Ask a question about your documents…",
                show_label=False,
                submit_btn=True,
            )
            with gr.Accordion("Retrieved passages", open=False):
                sources = gr.Markdown("_Ask a question to see which passages the answer used._")

    index_btn.click(index_files, files, status)
    question.submit(respond, [question, chatbot, model], [question, chatbot, sources])


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
