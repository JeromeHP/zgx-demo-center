"""
Deterministic detectors: regular expressions, gated by the checksum each
identifier format actually carries.

These are the exactness layer. GLiNER2 is tuned for recall and over-predicts;
the LLM finds context; neither can be trusted to reproduce a 16-digit card
number character for character. A Luhn-valid card number in the text is a card
number, full stop, so these fire at confidence 1.0 and skip the LLM entirely.

Labelled identifiers ("MRN: ...", "Badge #4471") are the other big class: the
value has no checksum, but the label in front of it is unambiguous, so they
fire at 0.9.
"""

from __future__ import annotations

import re

from backend.spans import Span

# -- checksums ---------------------------------------------------------------


def luhn_ok(digits: str) -> bool:
    if not digits.isdigit() or len(digits) < 2:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def npi_ok(npi: str) -> bool:
    """US National Provider Identifier: Luhn over the number prefixed with the
    card-issuer code 80840 (CMS NPI check digit spec)."""
    return len(npi) == 10 and npi.isdigit() and luhn_ok("80840" + npi)


def aba_ok(rtn: str) -> bool:
    if len(rtn) != 9 or not rtn.isdigit():
        return False
    d = [int(c) for c in rtn]
    return (3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])) % 10 == 0


def ssn_ok(area: str, group: str, serial: str) -> bool:
    return area not in ("000", "666") and not area.startswith("9") and group != "00" and serial != "0000"


def iban_ok(raw: str) -> bool:
    s = raw.replace(" ", "").upper()
    if not (15 <= len(s) <= 34) or not s[:2].isalpha() or not s[2:4].isdigit():
        return False
    moved = s[4:] + s[:4]
    try:
        return int("".join(str(int(c, 36)) for c in moved)) % 97 == 1
    except ValueError:
        return False


_CARD_PREFIX = re.compile(r"^(4|5[1-5]|2[2-7]|3[47]|6(?:011|5))")


def card_ok(digits: str) -> bool:
    return 13 <= len(digits) <= 19 and bool(_CARD_PREFIX.match(digits)) and luhn_ok(digits)


# -- patterns ----------------------------------------------------------------

_MONTHS = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
           r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
_DATE_RES = [
    (re.compile(r"(?<![\d/])(?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12]\d|3[01])[/-](?:19|20)\d{2}(?![\d/])"), 1.0),
    (re.compile(r"(?<!\d)(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])(?!\d)"), 1.0),
    (re.compile(r"(?<![\d.])(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])\.(?:19|20)\d{2}(?![\d.])"), 1.0),
    (re.compile(r"\b" + _MONTHS + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{2}\b"), 1.0),
    (re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\s+" + _MONTHS + r"\.?,?\s+(?:19|20)\d{2}\b"), 1.0),
    # month/year only ("since 06/2019", "exp. 08/2031")
    (re.compile(r"(?<![\d/])(?:0?[1-9]|1[0-2])/(?:19|20)\d{2}(?![\d/])"), 0.9),
]
_DOB_CONTEXT = re.compile(r"(?i)(?:\bDOB\b|D\.O\.B|\bborn\b|\bbirth|geb\.|date of birth)[^\n]{0,14}$")

_EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\"')\]]+")
_IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\d|\.\d)")
_PHONE_NANP = re.compile(r"(?<![\d-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\d-])")
_PHONE_INTL = re.compile(r"(?<![\w+])\+\d{1,3}(?:[\s.-]\d{1,5}){2,5}(?!\d)")
_PHONE_LABELLED = re.compile(r"(?i)\b(?:phone|tel|cell|mobile|fax)\b[:\s#.]*(\d{10})(?!\d)")
_SSN = re.compile(r"(?<![\d-])(\d{3})-(\d{2})-(\d{4})(?![\d-])")
_SSN_LABELLED = re.compile(r"(?i)\b(?:SSN|social security(?: number)?)\b[:\s#]*(\d{9})(?!\d)")
_CARD = re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])")
_CARD_MASKED = re.compile(r"(?<!\d)\d{4}[ -][X*]{4}[ -][X*]{4}[ -]\d{4}(?!\d)")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
_VIN = re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b")
_AGE_OVER_89 = re.compile(r"(?i)\b(?:aged?[:\s]+)(9\d|1[01]\d)\b|\b(9\d|1[01]\d)[- ](?:years?|yrs?)[- ]old\b")
_US_STATES = ("AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|"
              "NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY")
_ZIP_US = re.compile(r"\b(?:" + _US_STATES + r")\.?,?\s+(\d{5}(?:-\d{4})?)\b")
_ZIP_EU = re.compile(r"(?:^|,\s|\n)(\d{5})\s+(?=[A-ZÄÖÜ][a-zäöüß]{2,})")

# Labelled identifiers. The label is case-insensitive; the value is not, which
# is what stops "License Plate" from reading "Plate" as a licence number.
_VALUE = r"((?:[A-Z]{1,4}[ -])?[A-Z0-9][A-Z0-9-]{2,24})"
_LABELS: list[tuple[str, str, str]] = [
    ("MRN",             r"MRN|Medical Record(?: Number| No\.?)?|Med\. Rec\.", "mrn"),
    ("HEALTH_PLAN",     r"Member ID|Subscriber ID|Insurance ID|Policy(?=\s*(?:#|No\b|Number|:))|Group(?: No\.?| Number)",
                        "plan"),
    ("EMPLOYEE_ID",     r"Employee (?:ID|No\.?|Number)|Emp\.? ID|Staff ID|Personnel No\.?", "employee"),
    ("STUDENT_ID",      r"Student (?:ID|No\.?|Number)", "student"),
    ("CASE_NUMBER",     r"Case(?: File)?(?: No\.?| Number)?|Incident(?: Report)?(?: No\.?| Number)?|"
                        r"Report(?=\s*(?:#|No\b|Number))|Court Order|Docket(?: No\.?)?|Claim(?: No\.?)?", "case"),
    ("DRIVERS_LICENSE", r"Driver'?s? License(?: No\.?| Number)?|Driver License|DL", "dl"),
    ("VEHICLE_ID",      r"(?:License )?Plate|VIN|Tag No\.?", "vehicle"),
    ("LICENSE",         r"License(?! Plate)(?: No\.?| Number)?|Certificate(?: No\.?)?|Lic\.", "license"),
    ("PASSPORT",        r"Passport(?: No\.?| Number)?", "passport"),
    ("GOV_ID",          r"SID|FBI(?: No\.?| Number)?|State ID|Booking(?: No\.?)?|Tax ID|TIN|EIN|Steuer-?ID|"
                        r"National Insurance(?: No\.?)?", "govid"),
    ("BADGE",           r"Badge(?: No\.?| Number)?", "badge"),
    ("ACCOUNT",         r"Account(?: No\.?| Number)?|Acct\.?(?: No\.?)?|A/C", "account"),
    ("DEVICE_ID",       r"Serial(?: No\.?| Number)?|S/N|SN", "serial"),
]
# Labels match across any whitespace: a narrow table column turns "Member ID"
# into "Member\nID" in the extracted text.
_LABEL_RES = [(cat, re.compile(r"(?i:\b(?:" + lab.replace(" ", r"\s+") + r"))\b\.?[\s:#]*(?:No\.?|Number|#)?[\s:#]*"
                               + _VALUE), name)
              for cat, lab, name in _LABELS]
_TAX_SPACED = re.compile(r"(?i:\b(?:Tax ID|Steuer-?ID|TIN)\b)[\s:#]*(\d{2,3}(?: \d{3}){2,3})(?!\d)")
_NPI = re.compile(r"(?i:\bNPI\b)[\s:#]*(\d{10})(?!\d)")
_ROUTING = re.compile(r"(?i:\b(?:routing|ABA|RTN)\b)[^\d\n]{0,14}(\d{9})(?!\d)")


# Special-category data (GDPR Art. 9, FERPA disability/IEP details) written as
# prose. The agent's contextual read finds these most of the time; "most" is
# not good enough for a leak gate (measured: one run in three missed
# "speech-language impairment"), so the common forms get a deterministic floor.
# The POLICY decides what happens to them -- HIPAA keeps clinical content,
# FERPA and GDPR redact it -- so this list can be generous.
_CONDITIONS = (r"impairment|disorder|disability|syndrome|sclerosis|diabetes|epilepsy|autism|dyslexia|"
               r"depression|schizophrenia|dementia|leukemia|lymphoma|cancer|HIV|AIDS|hepatitis [ABC]|pregnancy")
# modifiers stop at these: "her multiple sclerosis" -> "multiple sclerosis"
_FUNCTION_WORDS = r"(?:her|his|their|its|my|our|your|a|an|the|of|with|for|this|that|and|or|to|in|has|had|have)\s"
_SPECIAL_RES = [
    # up to two lowercase/hyphenated modifiers + a condition word: "speech-language impairment",
    # "multiple sclerosis", "type 2 diabetes"
    (re.compile(r"\b(?:(?!" + _FUNCTION_WORDS + r")(?:[a-z][a-z-]+|type \d)\s){0,2}(?:" + _CONDITIONS + r")\b"),
     "condition"),
    (re.compile(r"\b(?:IEP|504 plan|individuali[sz]ed education (?:program|plan))\b", re.I), "iep"),
    (re.compile(r"\b(?:Lutheran|Catholic|Protestant|Methodist|Baptist|Evangelical|Mormon|Muslim|Islamic|"
                r"Jewish|Hindu|Buddhist|Sikh|atheist)\b"), "religion"),
    (re.compile(r"\b(?:trade|labou?r) union(?: member(?:ship)?)?\b|\bunion member(?:ship)?\b", re.I), "union"),
    (re.compile(r"\b(?:gay|lesbian|bisexual|transgender|non-binary)\b", re.I), "orientation"),
]
_SPECIAL_STOP = {"disorder", "disability", "impairment", "syndrome", "cancer", "depression"}   # the bare word alone


def _span(m: re.Match, group: int, cat: str, conf: float, detail: str) -> Span:
    a, b = m.span(group)
    return Span(a, b, m.string[a:b], cat, "rules", confidence=conf, detail=detail)


def detect(text: str) -> list[Span]:
    out: list[Span] = []

    for m in _EMAIL.finditer(text):
        out.append(_span(m, 0, "EMAIL", 1.0, "email"))
    for m in _URL.finditer(text):
        a, b = m.span()
        while b > a and text[b - 1] in ".,;:":
            b -= 1
        out.append(Span(a, b, text[a:b], "URL", "rules", 1.0, "url"))
    for m in _IPV4.finditer(text):
        out.append(_span(m, 0, "IP", 1.0, "ipv4"))

    for m in _SSN.finditer(text):
        if ssn_ok(*m.groups()):
            out.append(_span(m, 0, "SSN", 1.0, "ssn-format"))
    for m in _SSN_LABELLED.finditer(text):
        d = m.group(1)
        if ssn_ok(d[:3], d[3:5], d[5:]):
            out.append(_span(m, 1, "SSN", 1.0, "ssn-labelled"))

    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if card_ok(digits):
            out.append(_span(m, 0, "CREDIT_CARD", 1.0, "luhn"))
    for m in _CARD_MASKED.finditer(text):
        out.append(_span(m, 0, "CREDIT_CARD", 0.9, "masked-card"))
    for m in _IBAN.finditer(text):
        if iban_ok(m.group(0)):
            out.append(_span(m, 0, "ACCOUNT", 1.0, "iban-mod97"))
    for m in _NPI.finditer(text):
        if npi_ok(m.group(1)):
            out.append(_span(m, 1, "NPI", 1.0, "npi-luhn"))
    for m in _TAX_SPACED.finditer(text):
        out.append(_span(m, 1, "GOV_ID", 0.9, "labelled-tax-id"))
    for m in _ROUTING.finditer(text):
        if aba_ok(m.group(1)):
            out.append(_span(m, 1, "ROUTING", 1.0, "aba-checksum"))

    taken_phone: list[tuple[int, int]] = []
    for rx, detail in ((_PHONE_NANP, "phone-nanp"), (_PHONE_INTL, "phone-intl")):
        for m in rx.finditer(text):
            digits = re.sub(r"\D", "", m.group(0))
            if not 10 <= len(digits) <= 15:
                continue
            a, b = m.span()
            taken_phone.append((a, b))
            out.append(Span(a, b, text[a:b], "PHONE", "rules", 1.0, detail))
    for m in _PHONE_LABELLED.finditer(text):
        out.append(_span(m, 1, "PHONE", 0.9, "phone-labelled"))

    for rx, conf in _DATE_RES:
        for m in rx.finditer(text):
            a = m.start()
            is_dob = bool(_DOB_CONTEXT.search(text[max(0, a - 40):a]))
            out.append(_span(m, 0, "DOB" if is_dob else "DATE", conf, "date"))
    for m in _AGE_OVER_89.finditer(text):
        g = 1 if m.group(1) else 2
        out.append(_span(m, g, "AGE", 1.0, "age-over-89"))

    for m in _ZIP_US.finditer(text):
        out.append(_span(m, 1, "ZIP", 1.0, "zip-after-state"))
    for m in _ZIP_EU.finditer(text):
        out.append(_span(m, 1, "ZIP", 0.85, "postcode-before-city"))

    for m in _VIN.finditer(text):
        v = m.group(0)
        if sum(c.isdigit() for c in v) >= 3 and sum(c.isalpha() for c in v) >= 2:
            out.append(_span(m, 0, "VEHICLE_ID", 0.9, "vin-shape"))

    for rx, name in _SPECIAL_RES:
        for m in rx.finditer(text):
            if m.group(0).lower() in _SPECIAL_STOP:
                continue
            out.append(_span(m, 0, "SPECIAL", 0.85, f"special-{name}"))

    for cat, rx, name in _LABEL_RES:
        for m in rx.finditer(text):
            a, b = m.span(1)
            while b > a and text[b - 1] in "-.":
                b -= 1
            val = text[a:b]
            if sum(c.isdigit() for c in val) < 2:
                continue
            # Never label a phone number as an ID because "Report" sat in front of it.
            if any(pa <= a < pb for pa, pb in taken_phone):
                continue
            out.append(Span(a, b, val, cat, "rules", 0.9, f"labelled-{name}"))

    return out
