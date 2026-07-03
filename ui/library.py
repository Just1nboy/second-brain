"""Library screen: browse, search, rename, tag, delete; document view with
the cited passage highlighted."""

import html

import streamlit as st

from secondbrain import db
from secondbrain.pipeline import delete_document

SOURCE_ICONS = {
    "pdf": ":material/description:",
    "url": ":material/language:",
    "note": ":material/article:",
}


def _doc_detail(doc_id: str) -> None:
    doc = db.get_document(doc_id)
    if not doc:
        st.session_state.pop("open_doc_id", None)
        st.rerun()
        return

    if st.button("Back to library", icon=":material/arrow_back:"):
        st.session_state.pop("open_doc_id", None)
        st.session_state.pop("highlight_position", None)
        st.rerun()

    st.title(doc["title"])
    meta = f"{doc['source_type']} · added {doc['date_added'][:10]}"
    if doc["tags"]:
        meta += f" · tags: {doc['tags']}"
    if doc["source_path"]:
        meta += f" · {doc['source_path']}"
    st.caption(meta)

    text = doc["raw_text"]
    highlight = st.session_state.get("highlight_position")
    body = html.escape(text)
    if highlight is not None:
        chunk = db.get_chunk(doc_id, highlight)
        if chunk and chunk["char_start"] is not None:
            s, e = chunk["char_start"], chunk["char_end"]
            body = (
                html.escape(text[:s])
                + "<mark id='sb-highlight'>"
                + html.escape(text[s:e])
                + "</mark>"
                + html.escape(text[e:])
            )
            st.caption("The passage cited in your answer is highlighted below.")
    st.markdown(
        "<div style='white-space:pre-wrap; line-height:1.65; max-height:70vh; "
        "overflow-y:auto; padding:1rem 1.25rem; "
        f"border:1px solid rgba(128,128,128,.25);'>{body}</div>",
        unsafe_allow_html=True,
    )


def library_page():
    if st.session_state.get("open_doc_id"):
        _doc_detail(st.session_state["open_doc_id"])
        return

    st.title("Library")

    query = st.text_input(
        "Search",
        placeholder="Keyword search across your documents…",
        label_visibility="collapsed",
    )

    if query.strip():
        matches = db.keyword_search(query.strip())
        st.caption(f"{len(matches)} matching passage(s)")
        for m in matches:
            with st.container(border=True):
                st.markdown(f"**{m['title']}**")
                st.caption(m["snippet"])
                if st.button("Open", key=f"kw_{m['chunk_id']}",
                             icon=":material/open_in_new:"):
                    st.session_state["open_doc_id"] = m["document_id"]
                    st.session_state["highlight_position"] = m["position"]
                    st.rerun()
        return

    docs = db.list_documents()
    if not docs:
        st.info("Nothing here yet - head to **Add content** to fill your brain.")
        return

    st.caption(f"{len(docs)} document(s)")
    for doc in docs:
        icon = SOURCE_ICONS.get(doc["source_type"], ":material/article:")
        with st.container(border=True):
            col_info, col_open, col_menu = st.columns([6, 1.5, 1.5])
            col_info.markdown(f"{icon} **{doc['title']}**")
            tags = f" · tags: {doc['tags']}" if doc["tags"] else ""
            col_info.caption(
                f"{doc['source_type']} · {doc['num_chunks']} passages · "
                f"added {doc['date_added'][:10]}{tags}"
            )
            if col_open.button("Open", key=f"open_{doc['id']}", use_container_width=True):
                st.session_state["open_doc_id"] = doc["id"]
                st.session_state.pop("highlight_position", None)
                st.rerun()
            with col_menu.popover("More", use_container_width=True):
                new_title = st.text_input("Rename", value=doc["title"], key=f"rn_{doc['id']}")
                new_tags = st.text_input(
                    "Tags (comma-separated)", value=doc["tags"], key=f"tg_{doc['id']}"
                )
                if st.button("Save", key=f"sv_{doc['id']}", icon=":material/save:"):
                    db.rename_document(doc["id"], new_title.strip() or doc["title"])
                    db.set_tags(doc["id"], new_tags.strip())
                    st.rerun()
                st.divider()
                confirm = st.checkbox("Really delete?", key=f"cf_{doc['id']}")
                if st.button("Delete document", key=f"del_{doc['id']}",
                             icon=":material/delete:", disabled=not confirm):
                    delete_document(doc["id"])
                    st.toast(f"Deleted “{doc['title']}” and its vectors")
                    st.rerun()
