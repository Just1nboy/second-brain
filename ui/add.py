"""Add-content screen: drag-and-drop files, paste text, save a URL, and
configure/scan watched folders."""

from pathlib import Path

import streamlit as st

from secondbrain import config
from secondbrain.config import UPLOADS_DIR
from secondbrain.pipeline import ingest_file, ingest_text, ingest_url, scan_watch_folders


def _report(results) -> None:
    added = [r for r in results if r.status == "added"]
    dups = [r for r in results if r.status == "duplicate"]
    problems = [r for r in results if r.status in ("error", "empty")]
    if added:
        st.success("Added: " + ", ".join(r.title for r in added))
    if dups:
        st.info("Skipped duplicates: " + ", ".join(r.title for r in dups))
    for r in problems:
        st.error(f"{r.title}: {r.detail or r.status}")


def _unique_dest(name: str) -> Path:
    dest = UPLOADS_DIR / name
    stem, suffix = dest.stem, dest.suffix
    counter = 1
    while dest.exists():
        dest = UPLOADS_DIR / f"{stem}-{counter}{suffix}"
        counter += 1
    return dest


def add_page():
    cfg = config.load_config()
    st.title("Add content")

    tab_files, tab_paste, tab_url, tab_watch = st.tabs(
        [
            ":material/upload_file: Files",
            ":material/content_paste: Paste text",
            ":material/link: URL",
            ":material/folder: Watched folders",
        ]
    )

    with tab_files:
        uploads = st.file_uploader(
            "Drop .txt, .md, or .pdf files here",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )
        if uploads and st.button("Ingest files", type="primary"):
            progress = st.progress(0.0, text="Starting…")
            results = []
            for i, uploaded in enumerate(uploads):
                progress.progress(
                    i / len(uploads),
                    text=f"Processing {i + 1} of {len(uploads)}: {uploaded.name}",
                )
                dest = _unique_dest(uploaded.name)
                dest.write_bytes(uploaded.getbuffer())
                results.append(ingest_file(dest, cfg))
            progress.progress(1.0, text="Done")
            _report(results)

    with tab_paste:
        title = st.text_input("Title (optional)")
        text = st.text_area("Paste your text here", height=240)
        if st.button("Save note", type="primary"):
            fallback_title = next(
                (line.strip() for line in text.splitlines() if line.strip()), "Pasted note"
            )[:80]
            result = ingest_text(title.strip() or fallback_title, text, "note", None, cfg)
            _report([result])

    with tab_url:
        url = st.text_input("Article URL", placeholder="https://…")
        if st.button("Save article", type="primary") and url.strip():
            with st.spinner("Fetching and indexing the article…"):
                result = ingest_url(url.strip(), cfg)
            _report([result])

    with tab_watch:
        st.caption(
            "Files dropped into these folders are ingested automatically when the "
            "app starts (configurable in Settings), or whenever you click Scan now."
        )
        folders = list(cfg.get("watch_folders", []))
        for folder in folders:
            col_path, col_rm = st.columns([6, 1])
            col_path.code(folder)
            if col_rm.button("Remove", key=f"rmfolder_{folder}",
                             icon=":material/close:"):
                folders.remove(folder)
                cfg["watch_folders"] = folders
                config.save_config(cfg)
                st.rerun()

        new_folder = st.text_input(
            "Add a folder to watch", placeholder=r"C:\Users\you\Documents\notes"
        )
        if st.button("Add folder") and new_folder.strip():
            path = Path(new_folder.strip())
            if not path.is_dir():
                st.error("That folder doesn't exist.")
            elif str(path) in folders:
                st.info("That folder is already being watched.")
            else:
                folders.append(str(path))
                cfg["watch_folders"] = folders
                config.save_config(cfg)
                st.rerun()

        if folders and st.button("Scan now", type="primary", icon=":material/refresh:"):
            progress = st.progress(0.0, text="Scanning…")

            def on_progress(i, total, name):
                progress.progress(i / max(total, 1),
                                  text=f"Processing {i + 1} of {total}: {name}")

            results = scan_watch_folders(cfg, on_progress)
            progress.progress(1.0, text="Done")
            if results:
                _report(results)
            else:
                st.info("No new or changed files found.")
