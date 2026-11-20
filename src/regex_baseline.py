"""Rule-based baseline: regular expressions and keyword triggers.

This mirrors the pattern recognisers used by traditional PII scrubbers: it
finds identifiers with a recognisable surface form (e-mails, phone numbers,
card numbers, IBANs, IPs, ID formats, amounts, passwords after a trigger
word). It has no notion of context.
"""
import re

PATTERNS = [
    ("personal", r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    ("financial", r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"),          # IBAN
    ("financial", r"\b(?:\d{4}[ -]?){3}\d{4}\b|\b\d{4}[ -]?\d{6}[ -]?\d{5}\b"),            # cards
    ("financial", r"\b(?:bc1|[13])[a-km-zA-HJ-NP-Z1-9]{25,39}\b|\b0x[a-fA-F0-9]{40}\b"),  # crypto
    ("financial", r"(?:[$€£]|\b(?:USD|EUR|GBP|JPY|CHF)\s?)\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP|dollars|euros|pounds)\b"),
    ("identity", r"\b\d{3}-\d{2}-\d{4}\b"),                                                 # SSN
    ("identity", r"\b[A-Z]{2} ?\d{2} ?\d{2} ?\d{2} ?[A-D]\b"),                            # UK NINO
    ("identity", r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),                                           # IPv4
    ("identity", r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b"),                         # IPv6
    ("identity", r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"),                          # MAC
    ("identity", r"\b[A-HJ-NPR-Z0-9]{17}\b"),                                               # VIN
    ("personal", r"(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?\d{3,4}[ .-]\d{3,4}(?:[ .-]\d{3,4})?"),
]
TRIGGERS = [
    ("authentication", r"(?i)\b(?:password|passcode|pwd|pin)\b(?:\s+\w+){0,3}?\s*(?:is|:|=)\s*(\S+)"),
    ("identity", r"(?i)\b(?:passport|licen[cs]e|id|ssn)\s+(?:number|no\.?)?\s*(?:is\s+)?([A-Z0-9][A-Z0-9-]{5,})"),
]
COMPILED = [(c, re.compile(p)) for c, p in PATTERNS]
COMPILED_T = [(c, re.compile(p)) for c, p in TRIGGERS]


def predict_spans(text):
    spans = []
    taken = [False] * len(text)

    def add(s, e, c):
        while e > s and text[e - 1] in ".,;:!?)'\"":
            e -= 1
        if e - s < 2 or any(taken[s:e]):
            return
        for i in range(s, e):
            taken[i] = True
        spans.append([s, e, c])

    for c, rx in COMPILED_T:
        for m in rx.finditer(text):
            add(m.start(1), m.end(1), c)
    for c, rx in COMPILED:
        for m in rx.finditer(text):
            if c == "personal" and rx.pattern.startswith("(?:\\+") and sum(ch.isdigit() for ch in m.group()) < 7:
                continue
            add(m.start(), m.end(), c)
    return sorted(spans)
