"""Hide personal details in a recorded call before it is judged or stored.

Runs locally, on a normalized call (app.core.call_sources), BEFORE anything is written to
the database or sent to the LLM. Four layers, applied in this order:

  1. Known values — what the agent itself collected (`fields`): names, dates of birth,
     member ids, phone numbers... Each is hidden wherever it appears, including the
     spoken forms of a date ("March ninth nineteen eighty-five").
  2. Names — Presidio's PERSON recognizer (spaCy en_core_web_sm) over every caller and
     agent line. Each person found gets one stable tag per call ([PERSON], [PERSON_2]...),
     and every part of their name (>= 3 letters) is hidden too.
  3. Patterns — phone numbers, emails, dates that include a year, long digit ids, long
     runs of spoken digits.
  4. Traces — the agent's per-turn metadata gets layers 1, 2 and phone/email only: date
     and id patterns would also hide timestamps and internal ids, which are not personal.

Presidio's own DATE_TIME recognizer is NOT used: it tags "end of the week" and "tomorrow",
which the Judge needs to see.

FAIL CLOSED: if Presidio or the spaCy model is unavailable, `redact_call` raises
RedactionUnavailable and the import is refused. There is no fallback to storing text that
was not checked for names.
"""
import logging
import re
import threading
from datetime import date

log = logging.getLogger(__name__)


class RedactionUnavailable(RuntimeError):
    """Presidio (or its spaCy model) is not installed, so calls cannot be imported safely."""


# --- Presidio, loaded once, lazily ------------------------------------------------------
_ENGINE = None
_ENGINE_LOCK = threading.Lock()
SPACY_MODEL = "en_core_web_sm"
PERSON_MIN_SCORE = 0.5


def _engine():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            # Presidio logs a warning per non-English recognizer it skips and per spaCy
            # label it doesn't map — dozens of lines of noise on every load.
            logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
            try:
                from presidio_analyzer import AnalyzerEngine
                from presidio_analyzer.nlp_engine import NlpEngineProvider

                provider = NlpEngineProvider(nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
                })
                _ENGINE = AnalyzerEngine(
                    nlp_engine=provider.create_engine(), supported_languages=["en"]
                )
            except Exception as e:  # ImportError, missing model (OSError), ...
                raise RedactionUnavailable(
                    "personal-detail redaction is unavailable (Presidio / spaCy "
                    f"'{SPACY_MODEL}' could not load: {type(e).__name__}), so calls were not "
                    "imported. Install them with: pip install -r requirements.txt"
                ) from e
    return _ENGINE


def check_available() -> None:
    """Raise RedactionUnavailable now rather than halfway through an import."""
    _engine()


# --- words ---------------------------------------------------------------------------------
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORD_ONES = {"one": "first", "two": "second", "three": "third", "five": "fifth",
             "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def _num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + ("-" + _ONES[ones] if ones else "")


def _ordinal_words(n: int) -> str:
    words = _num_words(n)
    head, _, last = words.rpartition("-")
    if last in _ORD_ONES:
        last = _ORD_ONES[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return f"{head}-{last}" if head else last


def _ordinal_suffix(n: int) -> str:
    if 11 <= n % 100 <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def _year_words(y: int) -> list[str]:
    """1985 -> nineteen eighty-five; 2003 -> two thousand three / twenty oh three."""
    out = []
    hi, lo = divmod(y, 100)
    if 2000 <= y < 2010:
        out.append("two thousand" + (f" {_ONES[lo]}" if lo else ""))
        if lo:
            out.append(f"twenty oh {_ONES[lo]}")
    elif 2010 <= y < 2100:
        out.append(f"two thousand {_num_words(lo)}")
        out.append(f"twenty {_num_words(lo)}")
    else:
        out.append(f"{_num_words(hi)} " + (f"oh {_ONES[lo]}" if 0 < lo < 10
                                            else _num_words(lo) if lo else "hundred"))
    return out


def date_variants(d: date) -> list[str]:
    """Ways a caller or transcript might say this date, most specific first."""
    month = MONTHS[d.month - 1]
    days = [str(d.day), _ordinal_suffix(d.day), _ordinal_words(d.day)]
    years = [str(d.year), *_year_words(d.year)]
    variants = []
    for day in days:
        for year in years:
            variants += [f"{month} {day}, {year}", f"{month} {day} {year}",
                         f"{day} {month} {year}", f"the {day} of {month} {year}",
                         f"{day} of {month} {year}"]
    variants += [
        f"{d.month:02d}/{d.day:02d}/{d.year}", f"{d.month}/{d.day}/{d.year}",
        f"{d.month:02d}-{d.day:02d}-{d.year}", f"{d.month}-{d.day}-{d.year}",
        d.isoformat(),
    ]
    variants += [f"{month} {day}" for day in days]
    variants += [f"the {day} of {month}" for day in days]
    variants += _year_words(d.year)
    # Hyphen and space versions of compound numbers ("eighty-five" / "eighty five").
    variants += [v.replace("-", " ") for v in variants if "-" in v and "/" not in v]
    return variants


# --- what counts as sensitive in a collected field ------------------------------------------
_SENSITIVE_KEY = re.compile(
    r"name|phone|mobile|email|address|street|city|zip|postal|ssn|social|dob|birth|"
    r"\bid\b|_id|id_|member|medi|account|insur|policy|cin|mrn|patient|caller|guardian",
    re.I,
)
_ISO_DATE = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})")
_TRIVIAL = {"yes", "no", "y", "n", "true", "false", "none", "null", "ok", "okay", "unknown", "n/a"}


def _field_tag(key: str, value: str) -> str | None:
    """The tag a collected value is replaced with, or None when it is not sensitive."""
    v = value.strip()
    if len(v) < 2 or v.lower() in _TRIVIAL:
        return None
    k = key.lower()
    is_date = bool(_ISO_DATE.match(v))
    if "dob" in k or "birth" in k:
        return "DOB"
    if "phone" in k or "mobile" in k:
        return "PHONE"
    if "email" in k:
        return "EMAIL"
    if any(w in k for w in ("address", "street", "city", "zip", "postal")):
        return "ADDRESS"
    if "name" in k:
        return "PERSON"
    if is_date:
        return "DATE"
    if _SENSITIVE_KEY.search(k) or sum(c.isdigit() for c in v) >= 4:
        return "ID"
    return None


# --- patterns -------------------------------------------------------------------------------
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_PHONE = re.compile(
    r"(?<![\w])(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"
)
_MONTH_RE = "(?:" + "|".join(MONTHS) + r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?"
_NUM_WORD = (r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
             r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
             r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|and)")
_ORD_WORD = (r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
             r"eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|"
             r"eighteenth|nineteenth|twentieth|thirtieth|(?:twenty|thirty)[\s-]"
             r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth))")
_DAY = rf"(?:\d{{1,2}}(?:st|nd|rd|th)?|{_ORD_WORD})"
_YEAR = rf"(?:\d{{4}}|(?:nineteen|twenty|two thousand)(?:[\s-]+{_NUM_WORD})*)"
_DATES = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2})\b"),
    re.compile(rf"\b{_MONTH_RE}\s+{_DAY},?\s+(?:of\s+)?{_YEAR}\b", re.I),
    re.compile(rf"\b(?:the\s+)?{_DAY}\s+(?:of\s+)?{_MONTH_RE},?\s+{_YEAR}\b", re.I),
]
_LONG_ID = re.compile(r"\b(?=(?:[A-Za-z-]*\d){6})[A-Za-z0-9-]{6,}\b")
_DIGIT_WORD = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
_SPOKEN_DIGITS = re.compile(rf"\b{_DIGIT_WORD}(?:[\s,.-]+{_DIGIT_WORD}){{5,}}\b", re.I)


def _sub_literal(text: str, needle: str, tag: str) -> str:
    """Replace `needle` case-insensitively, only as a whole word/phrase."""
    if not needle.strip():
        return text
    pattern = r"(?<![\w])" + re.escape(needle).replace(r"\ ", r"[\s,]+") + r"(?![\w])"
    return re.sub(pattern, f"[{tag}]", text, flags=re.I)


class _CallRedactor:
    """Per-call state: which values and names are hidden, and each name's stable tag."""

    def __init__(self, fields: list[dict], allow_words: set[str]):
        self.allow = {w.lower() for w in allow_words if w}
        # (needle, tag), applied longest first so "March ninth 1985" beats "March ninth".
        self.literals: list[tuple[str, str]] = []
        self.person_tags: dict[str, str] = {}   # lowercased full name -> tag
        self._name_seq = 0
        self.field_tags: dict[int, str] = {}
        for i, f in enumerate(fields):
            tag = _field_tag(f.get("key", ""), f.get("value", ""))
            if not tag:
                continue
            self.field_tags[i] = tag
            value = f["value"].strip()
            if tag == "PERSON":
                self.add_person(value)
                continue
            m = _ISO_DATE.match(value)
            if m:
                try:
                    d = date(int(m[1]), int(m[2]), int(m[3]))
                except ValueError:
                    d = None
                if d:
                    self.literals += [(v, tag) for v in date_variants(d)]
                    continue
            self.literals.append((value, tag))

    def add_person(self, name: str) -> None:
        name = " ".join(name.split())
        key = name.lower()
        if not key or key in self.allow or key in self.person_tags:
            return
        parts = [p for p in re.split(r"[\s,]+", name) if len(p) >= 3]
        if parts and all(p.lower() in self.allow for p in parts):
            return
        # A name sharing a word (>= 3 letters) with one we already have — "Maria" after
        # "Maria Gonzalez" — is the same person and keeps that person's tag.
        words = {p.lower() for p in parts if p.lower() not in self.allow}
        for known, tag in self.person_tags.items():
            if words & {w for w in re.split(r"[\s,]+", known) if len(w) >= 3}:
                self.person_tags[key] = tag
                return
        self._name_seq += 1
        self.person_tags[key] = "PERSON" if self._name_seq == 1 else f"PERSON_{self._name_seq}"

    def _name_literals(self) -> list[tuple[str, str]]:
        out = []
        for name, tag in self.person_tags.items():
            out.append((name, tag))
            out += [(p, tag) for p in re.split(r"[\s,]+", name)
                    if len(p) >= 3 and p.lower() not in self.allow]
        return out

    def _literals(self) -> list[tuple[str, str]]:
        seen, out = set(), []
        for needle, tag in sorted(self.literals + self._name_literals(),
                                  key=lambda nt: len(nt[0]), reverse=True):
            if needle.lower() not in seen:
                seen.add(needle.lower())
                out.append((needle, tag))
        return out

    def text(self, s: str, patterns: bool = True) -> str:
        for needle, tag in self._literals():
            s = _sub_literal(s, needle, tag)
        s = _EMAIL.sub("[EMAIL]", s)
        s = _PHONE.sub("[PHONE]", s)
        if patterns:
            for rx in _DATES:
                s = rx.sub("[DATE]", s)
            s = _SPOKEN_DIGITS.sub("[ID]", s)
            s = _LONG_ID.sub("[ID]", s)
        return s

    def trace(self, value):
        if isinstance(value, str):
            return self.text(value, patterns=False)
        if isinstance(value, dict):
            return {k: self.trace(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.trace(v) for v in value]
        return value


def find_people(texts: list[str], allow_words: set[str]) -> list[str]:
    """Names Presidio finds in these lines, in order of first appearance."""
    engine = _engine()
    allow = {w.lower() for w in allow_words}
    found: list[str] = []
    for t in texts:
        if not t.strip():
            continue
        for r in sorted(engine.analyze(text=t, language="en", entities=["PERSON"]),
                        key=lambda r: r.start):
            if r.score < PERSON_MIN_SCORE:
                continue
            name = " ".join(t[r.start:r.end].split()).strip(" ,.'\"")
            words = [w for w in name.split() if w.lower() not in allow]
            if words and len(" ".join(words)) >= 2:
                cleaned = " ".join(words)
                if cleaned.lower() not in (f.lower() for f in found):
                    found.append(cleaned)
    return found


def redact_call(call: dict, allow_words: set[str] | None = None) -> dict:
    """A copy of a normalized call with personal details replaced by tags.

    `allow_words` are never hidden — the words of the agent's own name, which Presidio
    would otherwise tag as people. Raises
    RedactionUnavailable when Presidio cannot run (fail closed).
    """
    allow = {w.lower() for w in (allow_words or set())}
    fields = call.get("fields") or []
    r = _CallRedactor(fields, allow)
    for name in find_people([t.get("text") or "" for t in call.get("turns") or []], allow):
        r.add_person(name)

    turns = [{
        "role": t["role"],
        "text": r.text(t.get("text") or ""),
        "trace": r.trace(t["trace"]) if t.get("trace") is not None else None,
    } for t in call.get("turns") or []]

    out_fields = []
    for i, f in enumerate(fields):
        tag = r.field_tags.get(i)
        out_fields.append({
            "key": f.get("key"),
            "value": f"[{tag}]" if tag else r.text(f.get("value") or ""),
            "status": f.get("status"),
            "attempts": f.get("attempts"),
        })

    return {
        **{k: call.get(k) for k in ("id", "started_at", "ended_at", "flow", "flow_version",
                                    "direction", "language", "transport")},
        "outcome": {k: r.text(str(v), patterns=False) for k, v in (call.get("outcome") or {}).items()},
        "turns": turns,
        "fields": out_fields,
        "people_hidden": len(set(r.person_tags.values())),
    }
