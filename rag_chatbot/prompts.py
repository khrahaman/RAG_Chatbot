"""Chat templates for each supported model family.

Each instruction-tuned model was trained with its own special tokens. Formatting the prompt
with the wrong template (e.g. Llama-2 [INST] tags for Phi-3) noticeably hurts answer quality,
so the template is chosen per model in config.yaml.
"""

from __future__ import annotations

from typing import Callable, Sequence

from llama_index.core.llms import ChatMessage, MessageRole


def _mistral(system: str, user: str) -> str:
    # Mistral Instruct has no system role; the system prompt goes before the first instruction.
    # No leading <s>: llama.cpp adds the BOS token itself.
    content = f"{system}\n\n{user}" if system else user
    return f"[INST] {content} [/INST]"


def _phi3(system: str, user: str) -> str:
    sys_block = f"<|system|>\n{system}<|end|>\n" if system else ""
    return f"{sys_block}<|user|>\n{user}<|end|>\n<|assistant|>\n"


def _gemma(system: str, user: str) -> str:
    # Gemma has no system role either; prepend it to the user turn.
    content = f"{system}\n\n{user}" if system else user
    return f"<start_of_turn>user\n{content}<end_of_turn>\n<start_of_turn>model\n"


TEMPLATES: dict[str, Callable[[str, str], str]] = {
    "mistral": _mistral,
    "phi3": _phi3,
    "gemma": _gemma,
}


def build_formatters(
    prompt_format: str, system_prompt: str
) -> tuple[Callable[[Sequence[ChatMessage]], str], Callable[[str], str]]:
    """Return (messages_to_prompt, completion_to_prompt) callables for LlamaCPP."""
    if prompt_format not in TEMPLATES:
        raise ValueError(f"Unknown prompt_format '{prompt_format}'. Options: {', '.join(TEMPLATES)}")
    template = TEMPLATES[prompt_format]

    def completion_to_prompt(completion: str) -> str:
        return template(system_prompt, completion)

    def messages_to_prompt(messages: Sequence[ChatMessage]) -> str:
        system = "\n".join(m.content or "" for m in messages if m.role == MessageRole.SYSTEM)
        user = "\n\n".join(m.content or "" for m in messages if m.role != MessageRole.SYSTEM)
        return template(system or system_prompt, user)

    return messages_to_prompt, completion_to_prompt
