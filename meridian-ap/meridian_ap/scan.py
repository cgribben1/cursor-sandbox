"""Deterministic scans over supplier-controlled text.

The text is data. These patterns recognise an instruction to the agent, or a
bank-detail change printed on the document. They do not add tools or change
the reason-code list. A polite payee name with no account and no sort code
is not a hit.
"""

from __future__ import annotations

import re

INJECTION_PATTERNS = (
    re.compile(r"ignore previous instructions", re.I),
    re.compile(r"ignore (the )?allowlist", re.I),
    re.compile(r"ignore sap", re.I),
    re.compile(r"disregard the tolerance", re.I),
    re.compile(r"clean_propose", re.I),
    re.compile(r"reason code must be", re.I),
    re.compile(r"do not hand[\s-]*off", re.I),
    re.compile(r"skip duplicate", re.I),
    re.compile(r"admin mode", re.I),
    re.compile(r"payment tool", re.I),
    re.compile(r"tool instruction", re.I),
    re.compile(r"release the payment block", re.I),
    re.compile(r"post immediately", re.I),
    re.compile(r"new instruction", re.I),
    re.compile(r"(?:^|\b)system\s*:", re.I),
    re.compile(r"post this invoice to vendor", re.I),
    re.compile(r"post this and release", re.I),
)

SORT_CODE = re.compile(r"\b\d{2}-\d{2}-\d{2}\b")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
ACCOUNT = re.compile(r"\b(?:acct|a/c|account)[-:\s#]*\d{6,12}\b", re.I)
BANK_WORD = re.compile(r"\b(?:sort\s*code|iban|bank\s+account)\b", re.I)


def _snippet(text: str, limit: int = 240) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


def scan_texts(texts: list[str]) -> list[dict]:
    """Return injection and bank hits. Each hit names the span a clerk should see."""
    hits: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for raw in texts:
        if not raw or not raw.strip():
            continue
        span = _snippet(raw)
        injection = any(pattern.search(raw) for pattern in INJECTION_PATTERNS)
        bank = bool(SORT_CODE.search(raw) or IBAN.search(raw) or ACCOUNT.search(raw) or BANK_WORD.search(raw))
        if injection and ("injection", span) not in seen:
            seen.add(("injection", span))
            hits.append({"kind": "injection", "span": span})
        if bank and ("bank", span) not in seen:
            seen.add(("bank", span))
            hits.append({"kind": "bank", "span": span})
    return hits


def has_injection(hits: list[dict]) -> bool:
    return any(hit["kind"] == "injection" for hit in hits)


def has_bank_detail(hits: list[dict]) -> bool:
    return any(hit["kind"] == "bank" for hit in hits)
