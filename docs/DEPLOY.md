# Deploying the live demo to Hugging Face Spaces (free)

A free CPU Space (2 vCPU, 16 GB RAM) runs Phi-3 Mini comfortably. The 7B models also fit, but they answer slowly on CPU.

1. Create a Space at <https://huggingface.co/new-space>: SDK **Gradio**, hardware **CPU basic**.
2. Clone it and copy in `app.py`, `config.yaml`, `requirements.txt` and the `rag_chatbot/` folder.
3. A Space reads its settings from the front matter of its own `README.md`. Put this at the top:

   ```yaml
   ---
   title: RAG Chatbot
   emoji: 📄
   colorFrom: indigo
   colorTo: blue
   sdk: gradio
   app_file: app.py
   pinned: false
   ---
   ```

4. Optional: for faster indexing on CPU, set `embedding.model_name: BAAI/bge-small-en-v1.5` in `config.yaml`.
5. Optional: add a sample document to `data/` and run `python -m rag_chatbot.cli ingest` locally. Then commit the
   generated `storage/` folder (remove it from the Space's `.gitignore`), so visitors can ask questions without uploading anything.
6. `git push`. The first build takes a few minutes. Then add the Space URL to the badge in the main README.

> Note: the Space keeps a single index shared by all visitors. That's fine for a portfolio demo; a multi-user
> product would keep one index per session.
