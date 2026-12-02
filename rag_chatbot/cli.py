"""Command-line interface.

    python -m rag_chatbot.cli ingest              # index everything in data/
    python -m rag_chatbot.cli ask "your question" # one question
    python -m rag_chatbot.cli chat                # interactive session
"""

from __future__ import annotations

import argparse
import logging

from rag_chatbot.config import load_config
from rag_chatbot.models import load_embedding, load_llm
from rag_chatbot.pipeline import Answer, RAGPipeline


def _print_answer(answer: Answer) -> None:
    print(f"\n{answer.text}\n")
    for i, src in enumerate(answer.sources, 1):
        page = f", p. {src.page}" if src.page else ""
        score = f" (score {src.score:.2f})" if src.score is not None else ""
        print(f"  [{i}] {src.file_name}{page}{score}")
    print(f"  ({answer.seconds:.1f}s)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your documents using a local LLM.")
    parser.add_argument("--config", help="Path to config.yaml")
    parser.add_argument("--model", help="Model key from config.yaml (e.g. phi3-mini, mistral-7b)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Build the vector index from the data directory")
    ask = sub.add_parser("ask", help="Ask a single question")
    ask.add_argument("question")
    sub.add_parser("chat", help="Interactive question loop")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    config = load_config(args.config)
    embed_model = load_embedding(config)

    if args.command == "ingest":
        # Indexing only needs embeddings, so the LLM is never loaded.
        pipeline = RAGPipeline(config, embed_model)
        count = pipeline.build_index()
        print(f"Indexed {count} document sections into {config.storage_dir}")
        return

    pipeline = RAGPipeline(config, embed_model)
    pipeline.load_or_build_index()  # index first, so the GPU is free for embedding
    pipeline.llm = load_llm(config, args.model)

    if args.command == "ask":
        _print_answer(pipeline.query(args.question))
        return

    print("Ask a question (empty line or Ctrl+C to quit).")
    try:
        while question := input("> ").strip():
            _print_answer(pipeline.query(question))
    except (KeyboardInterrupt, EOFError):
        pass


if __name__ == "__main__":
    main()
