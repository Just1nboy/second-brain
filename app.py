"""Second Brain - Streamlit entry point.

Run in a browser with:  streamlit run app.py
Run as a desktop app:   python desktop.py  (or Second Brain.bat)
"""

import streamlit as st

from secondbrain import config, db
from ui.add import add_page
from ui.ask import ask_page
from ui.insights import insights_page
from ui.library import library_page
from ui.settings import settings_page

st.set_page_config(
    page_title="Second Brain", page_icon=":material/psychology:", layout="wide"
)

db.init_db()

pages = {
    "ask": st.Page(ask_page, title="Ask", icon=":material/search:", url_path="ask",
                   default=True),
    "library": st.Page(library_page, title="Library", icon=":material/library_books:",
                       url_path="library"),
    "add": st.Page(add_page, title="Add content", icon=":material/add_circle:",
                   url_path="add"),
    "insights": st.Page(insights_page, title="Insights", icon=":material/insights:",
                        url_path="insights"),
    "settings": st.Page(settings_page, title="Settings", icon=":material/settings:",
                        url_path="settings"),
}
st.session_state["pages"] = pages
nav = st.navigation(list(pages.values()))

cfg = config.load_config()
if (
    cfg.get("auto_scan_on_start")
    and cfg.get("watch_folders")
    and not st.session_state.get("auto_scanned")
):
    st.session_state["auto_scanned"] = True
    from secondbrain.pipeline import scan_watch_folders

    with st.spinner("Checking watched folders for new files…"):
        results = scan_watch_folders(cfg)
    added = [r for r in results if r.status == "added"]
    if added:
        st.toast(f"Auto-ingested {len(added)} new file(s) from watched folders")

SOURCE_ICONS = {
    "pdf": ":material/description:",
    "url": ":material/language:",
    "note": ":material/article:",
}

with st.sidebar:
    st.markdown("## Second Brain")
    st.caption("Private, searchable memory of everything you save.")
    recent = db.recent_documents(5)
    if recent:
        st.divider()
        st.caption("Recently added")
        for doc in recent:
            title = doc["title"] if len(doc["title"]) <= 30 else doc["title"][:29] + "…"
            if st.button(
                title,
                key=f"recent_{doc['id']}",
                icon=SOURCE_ICONS.get(doc["source_type"], ":material/article:"),
                use_container_width=True,
            ):
                st.session_state["open_doc_id"] = doc["id"]
                st.session_state.pop("highlight_position", None)
                st.switch_page(pages["library"])

nav.run()
