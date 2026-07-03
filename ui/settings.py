"""Settings screen: models & API key, retrieval tuning, watched-folder
behaviour, and knowledge-base backup."""

import io
import os
import zipfile

import streamlit as st

from secondbrain import config, db

PROVIDER_LABELS = {
    "anthropic": "Claude API (best quality)",
    "ollama": "Ollama (fully local, free)",
    "none": "None - passages only, no AI answers",
}
ANTHROPIC_MODELS = ["claude-opus-4-8", "claude-sonnet-5", "claude-haiku-4-5"]


def _export_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(config.DATA_DIR.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(config.DATA_DIR))
    return buffer.getvalue()


def settings_page():
    cfg = config.load_config()
    st.title("Settings")

    counts = db.stats()
    col_docs, col_chunks = st.columns(2)
    col_docs.metric("Documents", counts["documents"])
    col_chunks.metric("Indexed passages", counts["chunks"])

    st.subheader("AI models")
    providers = list(PROVIDER_LABELS)
    provider = st.selectbox(
        "Answer generation (LLM)",
        providers,
        index=providers.index(cfg.get("llm_provider", "anthropic")),
        format_func=PROVIDER_LABELS.get,
    )
    cfg["llm_provider"] = provider

    if provider == "anthropic":
        has_env = bool(os.environ.get("ANTHROPIC_API_KEY"))
        has_key = bool(config.get_api_key())
        if has_key:
            source = "environment variable" if has_env else "OS keychain"
            st.caption(f"API key configured (from {source}).")
        else:
            st.caption("No API key configured yet.")
        new_key = st.text_input("Anthropic API key", type="password",
                                placeholder="sk-ant-…")
        col_save, col_clear = st.columns([1, 1])
        if col_save.button("Save key") and new_key:
            try:
                config.set_api_key(new_key)
                st.success("Saved to your OS keychain - never stored in plaintext.")
            except Exception as exc:
                st.error(f"Could not save to the keychain: {exc}")
        if col_clear.button("Clear stored key"):
            config.set_api_key("")
            st.info("Removed the key from the keychain.")
        cfg["anthropic_model"] = st.selectbox(
            "Model",
            ANTHROPIC_MODELS,
            index=ANTHROPIC_MODELS.index(cfg.get("anthropic_model"))
            if cfg.get("anthropic_model") in ANTHROPIC_MODELS else 0,
        )
    elif provider == "ollama":
        cfg["ollama_base_url"] = st.text_input("Ollama URL",
                                               value=cfg.get("ollama_base_url"))
        cfg["ollama_model"] = st.text_input("Ollama model",
                                            value=cfg.get("ollama_model"))

    st.caption(
        "Embeddings always run locally (MiniLM via ChromaDB), so your documents "
        "never leave this machine for indexing or search. Only the few passages "
        "relevant to a question are sent to the LLM - choose Ollama or None for "
        "a fully local, zero-cost setup."
    )

    st.subheader("Retrieval")
    cfg["chunk_size_chars"] = st.slider(
        "Chunk size (characters)", 500, 4000, int(cfg.get("chunk_size_chars", 1600)),
        step=100,
        help="Roughly 4 characters ≈ 1 token. Applies to newly ingested documents.",
    )
    cfg["chunk_overlap_chars"] = st.slider(
        "Chunk overlap (characters)", 0, 800, int(cfg.get("chunk_overlap_chars", 200)),
        step=50,
    )
    cfg["top_k"] = st.slider(
        "Passages retrieved per question", 3, 15, int(cfg.get("top_k", 6))
    )
    cfg["relevance_threshold"] = st.slider(
        "Minimum relevance", 0.0, 0.8, float(cfg.get("relevance_threshold", 0.25)),
        step=0.05,
        help="Below this the app says it has nothing on the topic instead of guessing.",
    )
    cfg["hybrid_search"] = st.toggle(
        "Hybrid search (semantic + keyword)",
        value=bool(cfg.get("hybrid_search", True)),
        help="Fuses vector search with BM25 keyword matching using Reciprocal "
             "Rank Fusion. Better at exact names, codes, and rare terms - "
             "scripts/eval.py measures the difference.",
    )
    cfg["query_rewrite"] = st.toggle(
        "Rewrite follow-up questions",
        value=bool(cfg.get("query_rewrite", True)),
        help="In a conversation, turns follow-ups like “what about the second "
             "one?” into standalone search queries using the LLM.",
    )

    st.subheader("Watched folders")
    cfg["auto_scan_on_start"] = st.toggle(
        "Scan watched folders when the app starts",
        value=bool(cfg.get("auto_scan_on_start", True)),
    )
    st.caption("Manage the folder list on the Add content screen.")

    if st.button("Save settings", type="primary", icon=":material/save:"):
        config.save_config(cfg)
        st.success("Settings saved.")

    st.subheader("Backup")
    st.caption(
        "Exports the entire knowledge base - documents, index, and settings - as "
        "a zip. Restore by unpacking it into the app's data/ folder."
    )
    if st.button("Prepare backup"):
        st.session_state["backup_bytes"] = _export_zip()
    if st.session_state.get("backup_bytes"):
        st.download_button(
            "Download second-brain-backup.zip",
            data=st.session_state["backup_bytes"],
            file_name="second-brain-backup.zip",
            mime="application/zip",
            icon=":material/download:",
        )
