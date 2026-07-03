"""Answer generation with citations. Providers: anthropic (API), ollama (local), none.

The system prompt forces grounded answers: every claim must cite a numbered
source passage, and the model must say plainly when the sources don't cover
the question instead of guessing.
"""

import json

SYSTEM_PROMPT = (
    "You are Second Brain, a personal knowledge assistant. Answer the user's "
    "question using ONLY the numbered source passages provided from their "
    "personal library. Rules:\n"
    "- Ground every claim in the sources and cite them inline like [1] or [2][3].\n"
    "- Citation numbers always refer to the sources provided with the CURRENT "
    "question, not sources from earlier in the conversation.\n"
    "- If the sources do not contain enough to answer, say plainly that the "
    "library has nothing on this - never guess or use outside knowledge.\n"
    "- Be concise and clear: plain prose, short paragraphs or bullets.\n"
    "- Never use em dashes; use commas, colons, or parentheses instead."
)

REWRITE_SYSTEM_PROMPT = (
    "You turn a follow-up question into a standalone search query. Using the "
    "conversation for context, resolve pronouns and references ('it', 'the "
    "second one', 'what about X') into explicit terms. Reply with ONLY the "
    "rewritten query - no quotes, no explanation. If the question already "
    "stands alone, reply with it unchanged."
)

MAX_HISTORY_TURNS = 6  # question/answer pairs of context carried into the LLM
_HISTORY_ANSWER_CHARS = 600  # old answers are context, not sources - keep them short


def build_prompt(question: str, hits: list[dict]) -> str:
    sources = "\n\n".join(
        f"[{i + 1}] (from \"{h['title']}\")\n{h['text']}" for i, h in enumerate(hits)
    )
    return f"Source passages from my personal library:\n\n{sources}\n\nQuestion: {question}"


def _history_messages(history: list[dict] | None) -> list[dict]:
    """Prior turns as chat messages: [{'question': ..., 'answer': ...}, ...]."""
    messages = []
    for turn in (history or [])[-MAX_HISTORY_TURNS:]:
        if not turn.get("answer"):
            continue
        messages.append({"role": "user", "content": turn["question"]})
        messages.append(
            {"role": "assistant", "content": turn["answer"][:_HISTORY_ANSWER_CHARS]}
        )
    return messages


def rewrite_query(question: str, history: list[dict], cfg: dict,
                  api_key: str | None) -> str:
    """Rewrite a follow-up into a standalone retrieval query using the
    conversation. Falls back to the original question on any failure -
    retrieval quality degrades gracefully, it never breaks."""
    context = "\n".join(
        f"User: {t['question']}\nAssistant: {(t.get('answer') or '')[:_HISTORY_ANSWER_CHARS]}"
        for t in history[-MAX_HISTORY_TURNS:]
    )
    prompt = f"Conversation so far:\n{context}\n\nFollow-up question: {question}"
    provider = cfg.get("llm_provider", "anthropic")
    try:
        if provider == "anthropic" and api_key:
            from anthropic import Anthropic

            resp = Anthropic(api_key=api_key).messages.create(
                model="claude-haiku-4-5",  # rewriting is easy - use the fast model
                max_tokens=200,
                system=REWRITE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            rewritten = resp.content[0].text.strip()
        elif provider == "ollama":
            import requests

            base = cfg.get("ollama_base_url", "http://localhost:11434").rstrip("/")
            resp = requests.post(
                f"{base}/api/chat",
                json={
                    "model": cfg.get("ollama_model", "llama3.1"),
                    "messages": [
                        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                },
                timeout=30,
            )
            resp.raise_for_status()
            rewritten = resp.json().get("message", {}).get("content", "").strip()
        else:
            return question
    except Exception:
        return question
    # A sane rewrite is a single short line; anything else means the model
    # rambled, and the original question is the safer query.
    if rewritten and "\n" not in rewritten and len(rewritten) <= 300:
        return rewritten
    return question


def stream_answer(question: str, hits: list[dict], cfg: dict, api_key: str | None,
                  history: list[dict] | None = None):
    """Yield answer text incrementally. Raises RuntimeError with a friendly
    message for configuration problems (no key, provider unreachable, etc.)."""
    provider = cfg.get("llm_provider", "anthropic")
    if provider == "anthropic":
        yield from _stream_anthropic(question, hits, cfg, api_key, history)
    elif provider == "ollama":
        yield from _stream_ollama(question, hits, cfg, history)
    else:
        raise RuntimeError(
            "No LLM is configured (provider is set to “none”). "
            "Use Passages mode, or pick a provider in Settings."
        )


def _stream_anthropic(question, hits, cfg, api_key, history=None):
    if not api_key:
        raise RuntimeError(
            "No Anthropic API key found. Add one in Settings (or set the "
            "ANTHROPIC_API_KEY environment variable), switch to Ollama, or use "
            "Passages mode."
        )
    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    messages = _history_messages(history)
    messages.append({"role": "user", "content": build_prompt(question, hits)})
    with client.messages.stream(
        model=cfg.get("anthropic_model", "claude-opus-4-8"),
        max_tokens=2000,
        system=SYSTEM_PROMPT,
        messages=messages,
    ) as stream:
        yield from stream.text_stream


def _stream_ollama(question, hits, cfg, history=None):
    import requests

    base = cfg.get("ollama_base_url", "http://localhost:11434").rstrip("/")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(_history_messages(history))
    messages.append({"role": "user", "content": build_prompt(question, hits)})
    payload = {
        "model": cfg.get("ollama_model", "llama3.1"),
        "messages": messages,
        "stream": True,
    }
    try:
        resp = requests.post(f"{base}/api/chat", json=payload, stream=True, timeout=120)
        resp.raise_for_status()
    except requests.ConnectionError:
        raise RuntimeError(
            f"Could not reach Ollama at {base}. Is `ollama serve` running?"
        )
    for line in resp.iter_lines():
        if not line:
            continue
        data = json.loads(line)
        piece = data.get("message", {}).get("content", "")
        if piece:
            yield piece
        if data.get("done"):
            break
