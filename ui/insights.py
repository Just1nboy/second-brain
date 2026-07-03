"""Insights screen: usage and retrieval-health metrics surfaced from the
query log - answer rate, latency percentiles, most-asked topics."""

from collections import Counter

import streamlit as st

from secondbrain import db


def _percentile(values: list[float], pct: float) -> float | None:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    idx = min(int(round(pct / 100 * (len(values) - 1))), len(values) - 1)
    return values[idx]


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"


def _top_topics(questions: list[str], n: int = 10) -> list[tuple[str, int]]:
    counter: Counter = Counter()
    for q in questions:
        seen = set()
        for term in db.fts_match_expression(q).replace('"', "").split(" OR "):
            if term and len(term) > 2 and term not in seen:
                seen.add(term)
                counter[term] += 1
    return [(term, count) for term, count in counter.most_common(n) if count > 1]


def insights_page():
    st.title("Insights")

    rows = db.query_log_rows(limit=2000)
    if not rows:
        st.info(
            "No questions asked yet - metrics about your usage, retrieval "
            "quality, and latency will appear here."
        )
        return

    st.caption(f"Based on the last {len(rows)} question(s).")

    answered = [r for r in rows if r.get("answered")]
    retrieval = [r["retrieval_ms"] for r in rows if r.get("retrieval_ms") is not None]
    answer_times = [r["answer_ms"] for r in rows if r.get("answer_ms") is not None]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Questions asked", len(rows))
    col2.metric(
        "Answer rate", f"{len(answered) / len(rows):.0%}",
        help="Share of questions where the library had relevant material "
             "(and the LLM call, if any, succeeded).",
    )
    col3.metric(
        "Retrieval p50 / p95",
        f"{_fmt_ms(_percentile(retrieval, 50))} / {_fmt_ms(_percentile(retrieval, 95))}",
        help="Time to embed the question and search the library.",
    )
    col4.metric(
        "Answer p50", _fmt_ms(_percentile(answer_times, 50)),
        help="Time for the LLM to stream a complete answer.",
    )

    col_days, col_topics = st.columns([3, 2])

    with col_days:
        st.subheader("Questions per day")
        per_day = Counter((r.get("timestamp") or "")[:10] for r in rows)
        per_day.pop("", None)
        days = sorted(per_day)[-30:]
        st.bar_chart({"questions": {d: per_day[d] for d in days}},
                     color="#7c66dc")

    with col_topics:
        st.subheader("Most-asked topics")
        topics = _top_topics([r["question"] or "" for r in rows])
        if topics:
            for term, count in topics:
                st.markdown(f"- **{term}** · {count}×")
        else:
            st.caption("Not enough repeated themes yet.")

    st.subheader("Recent questions")
    st.dataframe(
        [
            {
                "When": (r.get("timestamp") or "").replace("T", " "),
                "Question": r.get("question") or "",
                "Mode": r.get("mode") or "answer",
                "Sources": r.get("num_hits"),
                "Top relevance": (
                    f"{r['top_relevance']:.0%}"
                    if r.get("top_relevance") is not None else "n/a"
                ),
                "Retrieval": _fmt_ms(r.get("retrieval_ms")),
                "Answer": _fmt_ms(r.get("answer_ms")),
                "Answered": "yes" if r.get("answered") else "no",
            }
            for r in rows[:50]
        ],
        use_container_width=True,
        hide_index=True,
    )
