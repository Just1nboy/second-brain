"""Post-generation citation check: verify the [n] markers in an answer
against the sources that were actually provided.

Catches two failure modes of grounded generation:
- hallucinated citations - the model cites [7] when only 4 sources exist;
- uncited claims - sentences long enough to be factual assertions that
  carry no citation at all (the model may be drawing on outside knowledge).
"""

import re

CITATION_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

# Below this length a fragment is treated as connective tissue (a heading,
# a bullet lead-in, "In short:") rather than a factual claim.
MIN_CLAIM_CHARS = 60


def verify(answer: str, num_sources: int) -> dict:
    """Return a report on the answer's citations.

    - valid / invalid: citation indices in vs. out of the range 1..num_sources
    - uncited_claims: claim-length sentences with no citation marker
    - is_refusal heuristic is left to the caller: an answer with zero
      citations and no sources used is usually "the library has nothing".
    """
    cited = [int(n) for n in CITATION_RE.findall(answer)]
    valid = sorted({n for n in cited if 1 <= n <= num_sources})
    invalid = sorted({n for n in cited if not 1 <= n <= num_sources})

    uncited_claims = []
    for sentence in _SENTENCE_SPLIT.split(answer):
        stripped = sentence.strip().strip("-*#• ").strip()
        if len(stripped) >= MIN_CLAIM_CHARS and not CITATION_RE.search(stripped):
            uncited_claims.append(stripped)

    return {
        "valid": valid,
        "invalid": invalid,
        "uncited_claims": uncited_claims,
        "has_citations": bool(cited),
        "ok": not invalid and not uncited_claims and bool(cited),
    }


def summary_line(report: dict, num_sources: int) -> str:
    """One-line human summary for the UI."""
    if not report["has_citations"]:
        return ""
    parts = [f"{len(report['valid'])} of {num_sources} sources cited"]
    if report["invalid"]:
        bad = ", ".join(f"[{n}]" for n in report["invalid"])
        parts.append(f"invalid citation(s): {bad}")
    if report["uncited_claims"]:
        n = len(report["uncited_claims"])
        parts.append(f"{n} claim{'s' if n > 1 else ''} without a citation")
    return " · ".join(parts)
