"""Synthetic PII generation and a rule-based PII scrubber for Indian banking text.

Two halves that are deliberately kept apart:

* ``Faker``-style generators (``fake_*``) that create *valid-looking* Indian PII:
  Aadhaar numbers that pass the Verhoeff checksum, card numbers that pass Luhn, real PAN
  and IFSC shapes, +91 mobiles, UPI handles and e-mails.
* ``scrub()``, which finds PII with patterns plus checksum validation and replaces each
  span with a typed placeholder such as ``[AADHAAR]``.

The name list used by the scrubber (``SCRUBBER_NAME_GAZETTEER``) is intentionally *smaller*
than the one used by the generator, so name detection cannot pass just by memorising the
generator: names outside the gazetteer have to be caught from context cues
("my name is ...", "Regards, ...").
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

# --------------------------------------------------------------------------- checksums

_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(num: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def luhn_valid(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(num: str) -> str:
    for d in "0123456789":
        if luhn_valid(num + d):
            return d
    raise AssertionError("unreachable")


# --------------------------------------------------------------------------- generators

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Krishna", "Ishaan", "Rohan",
    "Ananya", "Diya", "Saanvi", "Aadhya", "Pari", "Myra", "Kavya", "Anika", "Riya", "Meera",
    "Rahul", "Priya", "Sneha", "Vikram", "Neha", "Karthik", "Lakshmi", "Suresh", "Farhan", "Zoya",
    "Gurpreet", "Harleen", "Joseph", "Mary", "Tenzin", "Bhavna", "Deepak", "Imran", "Nandini", "Omkar",
]
LAST_NAMES = [
    "Sharma", "Verma", "Iyer", "Nair", "Reddy", "Patel", "Shah", "Gupta", "Singh", "Kaur",
    "Mukherjee", "Banerjee", "Das", "Khan", "Qureshi", "Fernandes", "D'Souza", "Menon", "Pillai", "Joshi",
    "Kulkarni", "Deshpande", "Chatterjee", "Bose", "Rao", "Naidu", "Gill", "Sethi", "Malhotra", "Bhat",
]
# The scrubber only knows ~60% of the names the generator uses.
SCRUBBER_NAME_GAZETTEER = frozenset(FIRST_NAMES[::2] + FIRST_NAMES[1:20:3] + LAST_NAMES[::2] + LAST_NAMES[1:15:4])

BANK_CODES = ["SBIN", "HDFC", "ICIC", "UTIB", "KKBK", "PUNB", "BARB", "CNRB", "IDIB", "YESB"]
UPI_HANDLES = ["okaxis", "okhdfcbank", "oksbi", "okicici", "ybl", "paytm", "ibl", "axl"]
EMAIL_DOMAINS = ["gmail.com", "yahoo.co.in", "outlook.com", "rediffmail.com", "protonmail.com"]


def fake_name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def fake_aadhaar(rng: random.Random, grouped: bool | None = None) -> str:
    body = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    num = body + verhoeff_check_digit(body)
    if grouped is None:
        grouped = rng.random() < 0.6
    return f"{num[:4]} {num[4:8]} {num[8:]}" if grouped else num


def fake_pan(rng: random.Random) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return (
        "".join(rng.choice(letters) for _ in range(3))
        + "P"  # 4th char P = individual
        + rng.choice(letters)
        + f"{rng.randint(0, 9999):04d}"
        + rng.choice(letters)
    )


def fake_card(rng: random.Random, grouped: bool | None = None) -> str:
    prefix = rng.choice(["4", "5" + str(rng.randint(1, 5)), "6521", "6080"])  # Visa, MC, RuPay
    body = prefix + "".join(str(rng.randint(0, 9)) for _ in range(15 - len(prefix)))
    num = body + luhn_check_digit(body)
    if grouped is None:
        grouped = rng.random() < 0.5
    return " ".join(num[i:i + 4] for i in range(0, 16, 4)) if grouped else num


def fake_phone(rng: random.Random) -> str:
    num = str(rng.randint(6, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(9))
    style = rng.randint(0, 3)
    if style == 0:
        return num
    if style == 1:
        return "+91 " + num
    if style == 2:
        return f"+91-{num[:5]}-{num[5:]}"
    return f"0{num}"


def fake_email(rng: random.Random, name: str | None = None) -> str:
    name = name or fake_name(rng)
    first, last = name.lower().replace("'", "").split()[:2]
    local = rng.choice([f"{first}.{last}", f"{first}{rng.randint(1, 99)}", f"{first[0]}{last}", f"{last}.{first}{rng.randint(70, 99)}"])
    return f"{local}@{rng.choice(EMAIL_DOMAINS)}"


def fake_upi(rng: random.Random, name: str | None = None) -> str:
    name = name or fake_name(rng)
    first = name.lower().split()[0]
    local = rng.choice([first + str(rng.randint(10, 9999)), "".join(str(rng.randint(0, 9)) for _ in range(10))])
    return f"{local}@{rng.choice(UPI_HANDLES)}"


def fake_ifsc(rng: random.Random) -> str:
    return rng.choice(BANK_CODES) + "0" + "".join(rng.choice("0123456789ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(6))


def fake_account(rng: random.Random) -> str:
    n = rng.randint(11, 16)
    return str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(n - 1))


GENERATORS = {
    "NAME": fake_name, "AADHAAR": fake_aadhaar, "PAN": fake_pan, "CARD": fake_card, "PHONE": fake_phone,
    "EMAIL": fake_email, "UPI": fake_upi, "IFSC": fake_ifsc, "ACCOUNT": fake_account,
}
PII_TYPES = tuple(GENERATORS)

# --------------------------------------------------------------------------- scrubber


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str


_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
_UPI = re.compile(r"\b[A-Za-z0-9._-]{2,}@[A-Za-z]{2,}\b(?!\.)")
_PAN = re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b")
_IFSC = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_DIGIT_RUN = re.compile(
    r"(?<![\d,.₹/-])(?:"
    r"\+91[\s-]?\d{5}[\s-]?\d{5}"          # +91 98765 43210, +91-98765-43210, +919876543210
    r"|\d{4}(?:[ -]\d{4}){2,4}"             # 4-4-4 (Aadhaar) and 4-4-4-4 (card)
    r"|\d{5}[ -]\d{5}"                      # 98765 43210
    r"|\d{9,19}"                            # contiguous runs
    r")(?!\d|[,.]\d)"
)
_ACCOUNT_CUE = re.compile(r"(?:a/c|acct|account)(?:\s*(?:no\.?|number|#))?\s*(?:is|:|-)?\s*$", re.I)
_MONEY_CUE = re.compile(r"(?:rs\.?|inr|₹)\s*$", re.I)
_NAME_CUE = re.compile(
    r"(?<![A-Za-z])(?:my name is|this is|i am|i'm|name:|regards,?|thanks,?|thank you,?|dear|mr\.?|ms\.?|mrs\.?|"
    r"customer:?|holder:?|prepared for|imps to|imps/|beneficiary:?)\s*$",
    re.I,
)
# capitalised words that follow a cue but are not names ("Dear Sir", "This is Urgent")
_NOT_NAMES = frozenset({"Sir", "Madam", "Customer", "Team", "Bank", "Manager", "Urgent", "Regarding", "Please", "The", "My", "It", "Not", "Your", "Our", "All"})
# a capitalised word pair followed by contact details is a name even without a left cue ("Zoya Gupta, mobile ...")
_NAME_RIGHT_CUE = re.compile(r"\s*(?:,\s*(?:mobile|mob|ph|phone|e-?mail)\b|\((?:pan|a/c|mob)\b|\s+here\b)", re.I)
# reference numbers that look like Aadhaar/phone numbers but are not personal data
_REF_CUE = re.compile(r"(?:utr|ref(?:erence)?|ref no\.?|txn(?: id)?|transaction id|order id)\s*(?:no\.?|number|#)?\s*[:.-]?\s*$", re.I)
# published bank service numbers are not personal data
SERVICE_NUMBERS = frozenset({"9215676766", "18001234567", "18002586161"})
_CAP_WORD = re.compile(r"[A-Z]'[A-Z][a-z]+|[A-Z][a-z]+(?:'[A-Z][a-z]+)?")


def _classify_digits(text: str, m: re.Match) -> str | None:
    raw = m.group(0)
    digits = re.sub(r"\D", "", raw)
    before = text[max(0, m.start() - 30):m.start()]
    if _MONEY_CUE.search(before) or _REF_CUE.search(before) or digits in SERVICE_NUMBERS:
        return None
    phone_cue = re.search(r"(?:mobile|mob|ph|phone|call|whatsapp|contact)\b[^\d]{0,6}$", before, re.I)
    if len(digits) == 12 and digits[0] in "23456789" and verhoeff_valid(digits) and not raw.startswith("+") and not phone_cue:
        return "AADHAAR"
    if raw.startswith("+91") or (len(digits) == 12 and digits.startswith("91") and digits[2] in "6789" and " " not in raw.strip()[3:]):
        return "PHONE"
    if len(digits) == 11 and digits[0] == "0" and digits[1] in "6789":
        return "PHONE"
    if len(digits) == 10 and digits[0] in "6789":
        return "PHONE"
    if len(digits) == 12 and digits[0] in "23456789" and verhoeff_valid(digits):
        return "AADHAAR"
    if 13 <= len(digits) <= 19 and luhn_valid(digits):
        return "CARD"
    if 9 <= len(digits) <= 18 and _ACCOUNT_CUE.search(before):
        return "ACCOUNT"
    return None


def detect(text: str) -> list[Span]:
    """Return non-overlapping PII spans, longest/most specific first."""
    spans: list[Span] = []
    for m in _EMAIL.finditer(text):
        spans.append(Span(m.start(), m.end(), "EMAIL"))
    for m in _UPI.finditer(text):
        spans.append(Span(m.start(), m.end(), "UPI"))
    for m in _PAN.finditer(text):
        spans.append(Span(m.start(), m.end(), "PAN"))
    for m in _IFSC.finditer(text):
        spans.append(Span(m.start(), m.end(), "IFSC"))
    for m in _DIGIT_RUN.finditer(text):
        kind = _classify_digits(text, m)
        if kind:
            spans.append(Span(m.start(), m.end(), kind))
    # names: gazetteer hits, plus capitalised words right after a name cue
    for m in _CAP_WORD.finditer(text):
        word = m.group(0)
        cue = _NAME_CUE.search(text[max(0, m.start() - 20):m.start()])
        if word in _NOT_NAMES:
            continue
        end = m.end()
        nxt = _CAP_WORD.match(text, end + 1) if end < len(text) and text[end] == " " else None
        pair_end = nxt.end() if nxt else None
        right_cue = pair_end is not None and _NAME_RIGHT_CUE.match(text, pair_end)
        if word in SCRUBBER_NAME_GAZETTEER or cue or right_cue:
            spans.append(Span(m.start(), pair_end or end, "NAME"))
    # resolve overlaps: earliest start, then longest
    spans.sort(key=lambda s: (s.start, -(s.end - s.start)))
    out: list[Span] = []
    for s in spans:
        if out and s.start < out[-1].end:
            continue
        out.append(s)
    return out


def scrub(text: str) -> tuple[str, list[Span]]:
    """Replace every detected PII span with ``[KIND]``. Returns new text and the spans found."""
    spans = detect(text)
    parts, last = [], 0
    for s in spans:
        parts.append(text[last:s.start])
        parts.append(f"[{s.kind}]")
        last = s.end
    parts.append(text[last:])
    return "".join(parts), spans
