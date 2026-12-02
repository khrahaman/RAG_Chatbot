"""Typed access to config.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    repo_id: str
    filename: str
    prompt_format: str


@dataclass(frozen=True)
class LLMSettings:
    temperature: float = 0.1
    max_new_tokens: int = 256
    context_window: int = 3900
    n_gpu_layers: int = -1


@dataclass(frozen=True)
class EmbeddingSettings:
    model_name: str = "thenlper/gte-large"
    device: str = "auto"
    batch_size: int = 32


@dataclass(frozen=True)
class RetrievalSettings:
    chunk_size: int = 256
    chunk_overlap: int = 32
    similarity_top_k: int = 3


@dataclass(frozen=True)
class Config:
    models: dict[str, ModelSpec]
    default_model: str
    embedding: EmbeddingSettings
    data_dir: Path
    storage_dir: Path
    system_prompt: str
    llm: LLMSettings = field(default_factory=LLMSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)

    def model(self, key: str | None = None) -> ModelSpec:
        key = key or self.default_model
        if key not in self.models:
            raise KeyError(f"Unknown model '{key}'. Choose one of: {', '.join(self.models)}")
        return self.models[key]


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = path.resolve().parent

    models = {key: ModelSpec(key=key, **spec) for key, spec in raw["models"].items()}
    paths = raw.get("paths", {})

    return Config(
        models=models,
        default_model=raw.get("default_model", next(iter(models))),
        embedding=EmbeddingSettings(**raw.get("embedding", {})),
        data_dir=base / paths.get("data_dir", "data"),
        storage_dir=base / paths.get("storage_dir", "storage"),
        system_prompt=raw.get("system_prompt", "").strip(),
        llm=LLMSettings(**raw.get("llm", {})),
        retrieval=RetrievalSettings(**raw.get("retrieval", {})),
    )
