"""Text extraction from files and URLs.

Ingestion sources are pluggable: to support a new file type, add its
extension(s) and an extractor branch in extract_from_file().
"""

from pathlib import Path

TEXT_EXTS = {".txt", ".md", ".markdown"}
PDF_EXTS = {".pdf"}
SUPPORTED_EXTS = TEXT_EXTS | PDF_EXTS


def extract_from_file(path) -> tuple[str, str, str]:
    """Return (title, text, source_type) for a supported file."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in TEXT_EXTS:
        return path.stem, path.read_text(encoding="utf-8", errors="replace"), "note"
    if ext in PDF_EXTS:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return path.stem, "\n\n".join(pages).strip(), "pdf"
    raise ValueError(f"Unsupported file type: {ext or path.name}")


def extract_from_url(url: str) -> tuple[str, str]:
    """Fetch a web page and return (title, readable text)."""
    import requests
    from bs4 import BeautifulSoup

    resp = requests.get(
        url,
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0 (SecondBrain personal knowledge app)"},
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()
    title = url
    if soup.title and soup.title.string:
        title = soup.title.string.strip() or url
    main = soup.find("article") or soup.find("main") or soup.body or soup
    lines = [ln.strip() for ln in main.get_text(separator="\n").splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return title, text
