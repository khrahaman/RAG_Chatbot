# 📄 RAG Chatbot: chat with your documents, fully offline

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-0.14-8A2BE2)
![llama.cpp](https://img.shields.io/badge/llama.cpp-GGUF-black)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316?logo=gradio&logoColor=white)
<!-- After deploying (see docs/DEPLOY.md), uncomment and set your Space URL:
[![Live demo](https://img.shields.io/badge/🤗%20Live%20demo-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/<user>/<space>)
-->

A **retrieval-augmented generation (RAG)** chatbot that answers questions about your own PDFs, Word files and
notes. It uses **open-source LLMs running locally**, so documents never leave your machine and there are no
API costs. Every answer cites the passages it was based on.

<!-- Add a demo recording here: docs/demo.gif (record the app answering a question, ~10 s) -->
<!-- ![Demo](docs/demo.gif) -->

## ✨ Features

- **Private by design.** Quantized GGUF models (Phi-3 Mini, Mistral 7B, Gemma 7B) run on CPU or GPU through llama.cpp.
- **Source citations.** Each answer lists the file and page it came from, with the retrieved passages and their relevance scores.
- **Switch models from the UI.** Pick a model from the dropdown. Each one gets its own correct chat template.
- **Works with your files.** PDF, DOCX, TXT and Markdown. Upload in the browser or drop them into `data/`.
- **Persistent index.** Embeddings are computed once and saved to disk, so restarts are instant.
- **Configurable.** Models, chunking, top-k and the system prompt all live in [`config.yaml`](config.yaml).

## 🏗️ How it works

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (once)"]
        A[PDF / DOCX / TXT] --> B[Parse & split<br/>256-token chunks]
        B --> C[Embed<br/>gte-large]
        C --> D[(Vector index<br/>saved to disk)]
    end
    subgraph Query["Query (every question)"]
        Q[User question] --> E[Embed question]
        E --> F{Top-k<br/>similarity search}
        D --> F
        F --> G[Prompt = system + retrieved chunks + question]
        G --> H[Local LLM<br/>llama.cpp]
        H --> I[Answer + cited sources]
    end
```

1. **Ingest:** documents are parsed, split into overlapping ~256-token chunks, embedded with
   [`thenlper/gte-large`](https://huggingface.co/thenlper/gte-large), and stored in a LlamaIndex vector index.
2. **Retrieve:** the question is embedded the same way, and the 3 most similar chunks are retrieved.
3. **Generate:** the chunks and the question are formatted with the model's own chat template and sent to a
   4-bit quantized LLM running on llama.cpp. The prompt tells the model to answer only from the context.

## 🚀 Quickstart

```bash
git clone https://github.com/khrahaman/RAG_Chatbot.git
cd RAG_Chatbot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py          # open http://127.0.0.1:7860, upload a document, ask away
```

The first question downloads the selected model (about 2.4 GB for Phi-3 Mini) and caches it.

**Command line:**

```bash
python -m rag_chatbot.cli ingest                          # index everything in data/
python -m rag_chatbot.cli ask "When were the Laws of cricket first written down?"
python -m rag_chatbot.cli --model mistral-7b chat         # interactive session
```

### Run locally on an NVIDIA GPU (Windows)

No CUDA toolkit or C++ compiler is needed: both GPU libraries ship as prebuilt wheels. A recent NVIDIA driver is the only requirement.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install llama-cpp-python --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125
.venv\Scripts\python -m pip install -r requirements.txt
.\run_local.ps1
```

- The embedding model runs on the GPU automatically (`embedding.device: auto`), which is what makes indexing fast.
- Indexing never loads the LLM. It's loaded on the first question, so both don't compete for VRAM.
- `run_local.ps1` keeps the downloaded models in `.cache\` inside the project instead of filling up `C:`.
- On a 4 GB card, see the VRAM notes in [`config.yaml`](config.yaml).

**Colab:** [`notebooks/RAG_Chatbot_Demo.ipynb`](notebooks/RAG_Chatbot_Demo.ipynb) runs the whole pipeline on a free T4 GPU.

## 🗂️ Project structure

```
├── app.py                  # Gradio web UI
├── config.yaml             # models, chunking, retrieval, prompt
├── rag_chatbot/
│   ├── config.py           # typed config loading
│   ├── models.py           # LLM (llama.cpp) + embedding model loading
│   ├── prompts.py          # per-model chat templates (Mistral / Phi-3 / Gemma)
│   ├── pipeline.py         # ingest → index → retrieve → answer, with sources
│   └── cli.py              # command-line interface
├── notebooks/              # Colab demo + original experiments
├── data/                   # your documents (git-ignored)
└── docs/DEPLOY.md          # deploying to Hugging Face Spaces
```

## 🧠 Design decisions

| Decision | Why |
|---|---|
| **Local GGUF models instead of an API** | Keeps documents private, costs nothing to run, and works offline. Q4_K_M quantization brings a 7B model down to ~4 GB with little quality loss. |
| **Per-model prompt templates** | Mistral (`[INST]`), Phi-3 (`<\|user\|>`) and Gemma (`<start_of_turn>`) were each trained with their own special tokens. A generic template noticeably degrades answers. |
| **Small chunks (256 tokens) + top-3** | Keeps the retrieved context focused and well inside the 4K context window of the smaller models. |
| **`gte-large` embeddings** | Strong retrieval quality on the MTEB benchmark at a size that still runs on CPU. Swap in `bge-small` in the config for faster CPU indexing. |
| **Persisted index** | Embedding is the slowest step; it runs once instead of every time the app starts. |
| **Injectable LLM / embedder** | `RAGPipeline` takes the models as arguments, so it can be tested with mocks and no multi-GB downloads. |

## 🛣️ Roadmap

- [ ] Evaluation set with faithfulness and relevance scores (RAGAS)
- [ ] Benchmark table comparing models on latency and answer quality
- [ ] Conversational memory (follow-up questions)
- [ ] Hybrid search (BM25 + vectors) and re-ranking

## 🧰 Tech stack

Python · LlamaIndex · llama.cpp (llama-cpp-python) · Hugging Face Hub & sentence-transformers · Gradio
