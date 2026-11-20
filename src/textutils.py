"""Light-weight sentence splitter with character offsets."""
import re

SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
ABBREV = {"mr", "mrs", "ms", "mx", "dr", "prof", "st", "jr", "sr", "no", "vs",
          "etc", "e.g", "i.e", "u.s", "inc", "ltd", "co", "ave", "rd", "apt"}


def sentences(text):
    """Yield (start, end) of sentences, splitting after . ! ? + whitespace,
    except after common abbreviations such as 'Dr.' or 'Mr.'."""
    start = 0
    for m in SENT_END.finditer(text):
        prev = text[start:m.start()].split()
        if prev and prev[-1].rstrip(".").lower() in ABBREV:
            continue
        yield start, m.start()
        start = m.end()
    yield start, len(text)
