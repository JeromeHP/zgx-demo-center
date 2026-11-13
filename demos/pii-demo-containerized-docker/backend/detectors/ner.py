"""
GLiNER2-PII span detector (fastino/gliner2-privacy-filter-PII-multi, Apache-2.0).

Runs on CPU inside the container -- ~5 s to load, ~0.4 s per 1.5k-character
chunk on the Nano's Grace cores -- so it needs no GPU API and behaves the same
on the CUDA, ROCm and CPU-only install profiles.

It is the recall layer: its model card reports ~0.7 recall but ~0.35 precision
on SPY, mostly from over-calling names. That trade is deliberate here. A false
positive costs the agent one adjudication; a false negative is a leak.

The weights are read from PII_DETECTOR_PATH (the models/ directory mounted
read-only), never fetched at run time -- HF_HUB_OFFLINE is set in compose.
"""

from __future__ import annotations

import os
import threading

from backend.spans import Span

# Every label the checkpoint was trained on, mapped to our categories.
LABEL_MAP: dict[str, str] = {
    "person": "PERSON", "full_name": "PERSON", "first_name": "PERSON", "middle_name": "PERSON",
    "last_name": "PERSON", "date_of_birth": "DOB",
    "email": "EMAIL", "phone_number": "PHONE", "address": "ADDRESS", "street_address": "ADDRESS",
    "city": "LOCATION", "state_or_region": "STATE", "postal_code": "ZIP", "country": "COUNTRY",
    "government_id": "GOV_ID", "national_id_number": "GOV_ID", "passport_number": "PASSPORT",
    "drivers_license_number": "DRIVERS_LICENSE", "license_number": "LICENSE", "tax_id": "GOV_ID",
    "tax_number": "GOV_ID",
    "bank_account": "ACCOUNT", "account_number": "ACCOUNT", "routing_number": "ROUTING", "iban": "ACCOUNT",
    "payment_card": "CREDIT_CARD", "card_number": "CREDIT_CARD", "card_expiry": "CREDIT_CARD",
    "card_cvv": "CREDIT_CARD",
    "username": "RECORD_ID", "ip_address": "IP", "account_id": "RECORD_ID", "sensitive_account_id": "RECORD_ID",
    "password": "SECRET", "secret": "SECRET", "api_key": "SECRET", "access_token": "SECRET",
    "recovery_code": "SECRET",
    "sensitive_date": "DATE", "document_date": "DATE", "expiration_date": "DATE", "transaction_date": "DATE",
}
ALL_LABELS = sorted(LABEL_MAP)

# Always run, whatever the agent asks for -- the agent may widen the net, never
# narrow it below this.
MINIMUM_LABELS = [
    "person", "email", "phone_number", "street_address", "city", "postal_code", "date_of_birth",
    "national_id_number", "government_id", "passport_number", "drivers_license_number", "license_number",
    "account_number", "iban", "card_number", "ip_address", "sensitive_account_id", "tax_id",
]

# The model card's own advice: it over-calls names, so names need more
# evidence than the structured labels do.
THRESHOLDS = {"person": 0.5, "full_name": 0.5, "first_name": 0.55, "last_name": 0.55, "middle_name": 0.6}
DEFAULT_THRESHOLD = 0.4

CHUNK_CHARS = 1500
OVERLAP_CHARS = 200


def chunks(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[tuple[int, str]]:
    """(offset, chunk) pairs that overlap, broken at whitespace so a name is
    never cut in half at a boundary without also appearing whole in the next."""
    if len(text) <= size:
        return [(0, text)]
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind(" ", start + size - overlap, end)
            end = cut if cut > start else end
        out.append((start, text[start:end]))
        if end >= len(text):
            break
        nxt = text.rfind(" ", start, end - overlap)
        start = nxt + 1 if nxt > start else end - overlap
    return out


class NerDetector:
    name = "GLiNER2-PII"
    repo = "fastino/gliner2-privacy-filter-PII-multi"

    def __init__(self, path: str | None = None, model=None):
        self.path = path or os.getenv("PII_DETECTOR_PATH", "/app/models/gliner2-pii")
        self._model = model          # tests inject a fake with .extract_entities()
        self._lock = threading.Lock()
        self.error: str | None = None

    def available(self) -> bool:
        return self._model is not None or os.path.isfile(os.path.join(self.path, "model.safetensors"))

    def loaded(self) -> bool:
        return self._model is not None

    def load(self):
        with self._lock:
            if self._model is None:
                try:
                    from gliner2 import GLiNER2   # heavy (torch); imported only when used
                    self._model = GLiNER2.from_pretrained(self.path)
                    self.error = None
                except Exception as e:  # surfaced in /api/health and on the timeline
                    self.error = f"{type(e).__name__}: {e}"
                    raise
        return self._model

    def detect(self, text: str, labels: list[str] | None = None) -> list[Span]:
        model = self.load()
        wanted = sorted({*(labels or []), *MINIMUM_LABELS} & set(LABEL_MAP))
        threshold = min(THRESHOLDS.get(l, DEFAULT_THRESHOLD) for l in wanted)
        out: list[Span] = []
        seen: set[tuple[int, int, str]] = set()
        for offset, chunk in chunks(text):
            with self._lock:   # one forward pass at a time; torch already uses every core
                result = model.extract_entities(chunk, wanted, threshold=threshold,
                                                include_confidence=True, include_spans=True)
            for label, hits in (result.get("entities") or {}).items():
                floor = THRESHOLDS.get(label, DEFAULT_THRESHOLD)
                for h in hits or []:
                    if not isinstance(h, dict) or h.get("start") is None:
                        continue
                    conf = float(h.get("confidence", 0.0))
                    if conf < floor:
                        continue
                    a, b = offset + int(h["start"]), offset + int(h["end"])
                    a, b = _trim(text, a, b)
                    key = (a, b, label)
                    if b <= a or key in seen:
                        continue
                    seen.add(key)
                    out.append(Span(a, b, text[a:b], LABEL_MAP[label], "ner", confidence=conf, detail=label))
        return out

    def status(self) -> dict:
        return {"name": self.name, "repo": self.repo, "path": self.path, "available": self.available(),
                "loaded": self.loaded(), "error": self.error}


def _trim(text: str, a: int, b: int) -> tuple[int, int]:
    while a < b and text[a] in " \t\n,;:\"'":
        a += 1
    while b > a and text[b - 1] in " \t\n,;:\"'.":
        b -= 1
    return a, b
