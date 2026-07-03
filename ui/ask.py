"""Ask screen: multi-turn chat over the library. Follow-up questions are
rewritten into standalone queries, retrieval is hybrid (vector + BM25 + RRF),
answers stream with citations, and citations are verified after generation."""

import time

import streamlit as st

from secondbrain import citations, config, db, llm, search

MODE_ANSWER = "Answer with AI"
MODE_PASSAGES = "Passages only"

NO_MATCH_MESSAGE = (
    "I don't have anything on that in your library - try rephrasing the "
    "question, or add relevant material first."
)


def _open_source(document_id: str, position: int) -> None:
    st.session_state["open_doc_id"] = document_id
    st.session_state["highlight_position"] = position
    st.switch_page(st.session_state["pages"]["library"])


def _match_label(hit: dict) -> str:
    if hit.get("relevance") is None:
        return "keyword match"
    label = f"{hit['relevance']:.0%} match"
    if hit.get("matched") == "vector+keyword":
        label += " + keywords"
    return label


def _render_sources(hits: list[dict], turn_idx: int) -> None:
    st.markdown("**Sources**")
    for i, hit in enumerate(hits):
        label = f"[{i + 1}]  {hit['title']}  ·  {_match_label(hit)}"
        with st.expander(label):
            st.write(hit["text"])
            if st.button("Open document", key=f"open_{turn_idx}_{hit['chunk_id']}",
                         icon=":material/open_in_new:"):
                _open_source(hit["document_id"], hit["position"])


def _render_citation_check(turn: dict) -> None:
    report = turn.get("citation_report")
    if not report or not report["has_citations"]:
        return
    if report["invalid"]:
        bad = ", ".join(f"[{n}]" for n in report["invalid"])
        st.warning(
            f"This answer cites {bad}, which do(es) not exist among the "
            "sources below - treat those claims with suspicion."
        )
    line = citations.summary_line(report, len(turn["hits"]))
    if line:
        prefix = ":material/verified: " if report["ok"] else ""
        st.caption(f"{prefix}Citation check: {line}")
    if report["uncited_claims"]:
        with st.expander(f"{len(report['uncited_claims'])} claim(s) without a citation"):
            for claim in report["uncited_claims"]:
                st.markdown(f"- {claim}")


def _render_turn(turn: dict, turn_idx: int) -> None:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        if turn.get("rewritten"):
            st.caption(f"Searched for: “{turn['rewritten']}”")
        if not turn["hits"]:
            st.warning(NO_MATCH_MESSAGE)
            return
        if turn.get("error"):
            st.error(turn["error"])
            st.caption("Showing the most relevant passages instead:")
        elif turn["mode"] == MODE_ANSWER and turn.get("answer"):
            st.markdown(turn["answer"])
            _render_citation_check(turn)
        _render_sources(turn["hits"], turn_idx)


def _answer_turn(question: str, mode: str, turns: list[dict], cfg: dict) -> dict:
    """Run one turn live inside an assistant chat message (streaming), and
    return the finished turn dict for the transcript."""
    turn = {"question": question, "mode": mode, "hits": [], "answer": None,
            "rewritten": None, "error": None, "citation_report": None}
    api_key = config.get_api_key()
    history = [t for t in turns if t.get("answer")]

    search_query = question
    if history and cfg.get("query_rewrite", True) and cfg.get("llm_provider") != "none":
        with st.spinner("Interpreting the follow-up…"):
            search_query = llm.rewrite_query(question, history, cfg, api_key)
        if search_query != question:
            turn["rewritten"] = search_query
            st.caption(f"Searched for: “{search_query}”")

    t0 = time.perf_counter()
    with st.spinner("Searching your library…"):
        hits = search.retrieve(search_query, cfg)
    retrieval_ms = (time.perf_counter() - t0) * 1000
    turn["hits"] = hits
    top_relevance = max(
        (h["relevance"] for h in hits if h.get("relevance") is not None), default=None
    )

    if not hits:
        st.warning(NO_MATCH_MESSAGE)
        db.log_query(question, "", mode=mode, num_hits=0,
                     retrieval_ms=retrieval_ms, answered=False)
        return turn

    if mode == MODE_ANSWER:
        t1 = time.perf_counter()
        try:
            answer = st.write_stream(
                llm.stream_answer(question, hits, cfg, api_key, history=history)
            )
            answer_ms = (time.perf_counter() - t1) * 1000
            turn["answer"] = answer if isinstance(answer, str) else str(answer)
            turn["citation_report"] = citations.verify(turn["answer"], len(hits))
            _render_citation_check(turn)
            db.log_query(question, turn["answer"], mode="answer",
                         num_hits=len(hits), top_relevance=top_relevance,
                         retrieval_ms=retrieval_ms, answer_ms=answer_ms,
                         answered=True)
        except RuntimeError as exc:
            turn["error"] = str(exc)
            st.error(turn["error"])
            st.caption("Showing the most relevant passages instead:")
            db.log_query(question, "", mode="answer", num_hits=len(hits),
                         top_relevance=top_relevance, retrieval_ms=retrieval_ms,
                         answered=False)
        except Exception as exc:
            turn["error"] = f"The LLM call failed: {exc}"
            st.error(turn["error"])
            st.caption("Showing the most relevant passages instead:")
            db.log_query(question, "", mode="answer", num_hits=len(hits),
                         top_relevance=top_relevance, retrieval_ms=retrieval_ms,
                         answered=False)
    else:
        db.log_query(question, "", mode="passages", num_hits=len(hits),
                     top_relevance=top_relevance, retrieval_ms=retrieval_ms,
                     answered=True)

    _render_sources(hits, len(turns))
    return turn


def ask_page():
    cfg = config.load_config()
    stats = db.stats()

    st.title("Ask your second brain")

    if stats["documents"] == 0:
        st.info(
            "Your brain is empty - drop in a PDF or paste some notes to get started."
        )
        if st.button("Add your first document", type="primary",
                     icon=":material/add_circle:"):
            st.switch_page(st.session_state["pages"]["add"])
        return

    turns = st.session_state.setdefault("chat_turns", [])

    col_caption, col_mode, col_new = st.columns([3, 2.5, 1.5],
                                                vertical_alignment="center")
    col_caption.caption(
        f"{stats['documents']} documents · {stats['chunks']} passages indexed"
    )
    mode = col_mode.radio(
        "Mode", [MODE_ANSWER, MODE_PASSAGES], horizontal=True,
        label_visibility="collapsed", key="ask_mode",
    )
    if col_new.button("New chat", icon=":material/refresh:",
                      use_container_width=True, disabled=not turns):
        st.session_state["chat_turns"] = []
        st.rerun()

    for idx, turn in enumerate(turns):
        _render_turn(turn, idx)

    question = st.chat_input("Ask your second brain - follow-ups welcome…")
    if question and question.strip():
        question = question.strip()
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            turn = _answer_turn(question, mode, turns, cfg)
        turns.append(turn)
