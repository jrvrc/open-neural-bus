"""Chat-template prompt rendering, span alignment, and stop-token helpers.

Qwen2.5-Instruct checkpoints wrap the user prompt in a ChatML template
(``<|im_start|>user ... <|im_end|> <|im_start|>assistant``). Trigger-span
sensors were authored against the raw prompt text, so character offsets must be
mapped into the *rendered* template before token-offset alignment.  Base models
without a chat template keep the raw-prompt behaviour unchanged.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence


class ChatRenderError(ValueError):
    """Raised when the raw prompt cannot be located in a rendered chat template."""


DEFAULT_STOP_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")


def has_chat_template(tokenizer: Any) -> bool:
    """Return True when the tokenizer provides a non-empty ``chat_template``."""
    return bool(getattr(tokenizer, "chat_template", None))


def render_chat_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    use_chat_template: bool = True,
    system: Optional[str] = None,
    enable_thinking: Optional[bool] = None,
) -> str:
    """Render a single user prompt with the tokenizer's chat template when available.

    Base models (no ``chat_template``) or callers passing
    ``use_chat_template=False`` receive the prompt unchanged.  Thinking-capable
    templates (e.g. Qwen3) accept ``enable_thinking``; passing ``False`` is the
    template-level ``/no_think`` mode.  Templates without that switch ignore it.
    """
    if not use_chat_template or not has_chat_template(tokenizer):
        return prompt
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    kwargs: dict[str, Any] = {}
    template = str(getattr(tokenizer, "chat_template", "") or "")
    if enable_thinking is not None and "enable_thinking" in template:
        kwargs["enable_thinking"] = bool(enable_thinking)
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **kwargs
    )


def make_prompt_formatter(
    tokenizer: Any,
    *,
    use_chat_template: bool = True,
    system: Optional[str] = None,
):
    """Return a ``str -> str`` formatter suitable for ``ONBRuntime.prompt_formatter``."""
    def _format(prompt: str) -> str:
        return render_chat_prompt(
            tokenizer, prompt, use_chat_template=use_chat_template, system=system
        )
    return _format


def render_messages(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    use_chat_template: bool = True,
    add_generation_prompt: bool = True,
) -> str:
    """Render an OpenAI-style message list for completion generation."""
    normalized = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in messages
    ]
    if not normalized:
        normalized = [{"role": "user", "content": ""}]
    if use_chat_template and has_chat_template(tokenizer):
        return tokenizer.apply_chat_template(
            normalized, tokenize=False, add_generation_prompt=add_generation_prompt
        )
    # Minimal raw fallback for base models without a chat template.
    lines = [m["content"] for m in normalized if m.get("content")]
    text = "\n".join(lines)
    if add_generation_prompt:
        text += "\n"
    return text


def prompt_text_offset(prompt: str, rendered: str) -> int:
    """Offset of the raw prompt substring inside the rendered template text.

    Leading/trailing whitespace in the raw prompt is tolerated by returning the
    adjusted base offset ``rendered_index(stripped) - stripped_index(raw)`` so
    downstream character-span shifts still point at the exact raw characters.
    """
    if rendered == prompt:
        return 0
    if not prompt:
        return 0
    idx = rendered.find(prompt)
    if idx >= 0:
        return idx
    stripped = prompt.strip()
    if stripped:
        idx_stripped = rendered.find(stripped)
        if idx_stripped >= 0:
            return idx_stripped - prompt.find(stripped)
    raise ChatRenderError(
        "raw prompt not found inside rendered chat template; cannot align trigger spans"
    )


def shift_char_spans(
    prompt: str,
    rendered: str,
    char_spans: Iterable[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Shift raw-prompt character spans into the rendered template string."""
    base = prompt_text_offset(prompt, rendered)
    return [(base + int(start), base + int(end)) for start, end in char_spans]


def token_offsets(tokenizer: Any, text: str) -> list[tuple[int, int]]:
    """Character offset mapping for ``text`` without special tokens."""
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    return [tuple(int(v) for v in pair) for pair in enc["offset_mapping"]]


def char_spans_to_token_indices(
    char_spans: Sequence[tuple[int, int]],
    offsets: Sequence[tuple[int, int]],
) -> list[int]:
    """Map positive character spans to overlapping non-empty token positions."""
    if not char_spans:
        return []
    keep: list[int] = []
    for i, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        if any(start < char_end and end > char_start for char_start, char_end in char_spans):
            keep.append(i)
    return keep


def span_token_indices_for_prompt(
    tokenizer: Any,
    prompt: str,
    char_spans: Sequence[tuple[int, int]],
    *,
    use_chat_template: bool = True,
) -> tuple[list[int], str]:
    """Return trigger token indices aligned inside the rendered prompt and the text."""
    rendered = render_chat_prompt(tokenizer, prompt, use_chat_template=use_chat_template)
    shifted = shift_char_spans(prompt, rendered, char_spans)
    offsets = token_offsets(tokenizer, rendered)
    return char_spans_to_token_indices(shifted, offsets), rendered


def stop_token_ids(tokenizer: Any) -> list[int]:
    """Collect EOS plus chat stop tokens such as ``<|im_end|>`` when present."""
    ids: list[int] = []

    def _add(value: Any) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, int):
            if value >= 0 and value not in ids:
                ids.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                _add(item)

    _add(getattr(tokenizer, "eos_token_id", None))
    vocab = None
    if hasattr(tokenizer, "get_vocab"):
        try:
            vocab = tokenizer.get_vocab()
        except Exception:  # pragma: no cover - defensive for custom tokenizers
            vocab = None
    for token in ("<|im_end|>", "<|endoftext|>"):
        tid: Any = None
        if isinstance(vocab, Mapping):
            tid = vocab.get(token)
        if tid is None:
            try:
                converted = tokenizer.convert_tokens_to_ids(token)
            except Exception:
                converted = None
            if (converted is not None
                    and converted != getattr(tokenizer, "unk_token_id", None)):
                tid = converted
        _add(tid)
    return ids


def strip_stop_markers(text: str) -> str:
    """Truncate decoded text at the first chat/control stop marker."""
    cut = len(text)
    for marker in DEFAULT_STOP_MARKERS:
        idx = text.find(marker)
        if 0 <= idx < cut:
            cut = idx
    return text[:cut]
