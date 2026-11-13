"""Citizen status notes: what the resident who reported it is told.

The 311 data has an empty `status_notes` column on every row -- residents get
no update. This writes one per request from the plan's FACTS only:

  scheduled    the date a (SIMULATED) crew or inspector is planned to be there
  booked       the date of an appointment slot
  escalated    passed to a supervisor at the owning agency
  transferred  handed to a partner agency, with their target date
  in queue     not on tomorrow's routes: the playbook's target date
  duplicate    added to an earlier open report nearby

A template states the facts. The model may then POLISH it (warmer, plainer,
or in Spanish), and that rewrite is checked before anyone sees it: every
date string, request number and agency name must survive verbatim, it may
introduce no number that was not in the template, and it may not say the
problem is fixed / repaired / resolved -- the plan says when work is planned,
not that it is done. A rewrite that fails keeps the template, and the UI
says which check failed.

Notes never quote the resident's own description back (privacy; and the
note is about what happens next, not what they said).
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import asdict, dataclass

from backend.agent.world import WorkItem
from backend.playbooks import PinnedPlaybooks

LANGS = {"en": "English", "es": "Spanish"}
MONTHS = {"en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                 "November", "December"],
          "es": ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
                 "noviembre", "diciembre"]}
DAYS = {"en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "es": ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]}
DONE_WORDS = {"en": ("fixed", "repaired", "resolved", "completed", "taken care of", "cleaned up"),
              "es": ("arreglado", "reparado", "resuelto", "completado", "solucionado", "limpiado")}
POLISH_OPTIONS = {"temperature": 0.3, "num_predict": 1500}


def fmt_date(d: dt.date | None, lang: str = "en") -> str | None:
    if d is None:
        return None
    if lang == "es":
        return f"{DAYS['es'][d.weekday()]} {d.day} de {MONTHS['es'][d.month - 1]} de {d.year}"
    return f"{DAYS['en'][d.weekday()]}, {MONTHS['en'][d.month - 1]} {d.day}, {d.year}"


@dataclass
class Note:
    ref: str
    rid: str
    lang: str
    kind: str
    text: str
    template: str
    by: str = "template"          # template | model
    check: str = ""               # why a model rewrite was rejected, if it was
    rejected: str = ""            # the rewrite that failed the check, shown for transparency
    header: str = ""              # "Request SR-...": the number travels in the header, like an SMS/email subject
    must_keep: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["must_keep"] = list(self.must_keep)
        return d


def kind_of(it: WorkItem) -> str:
    if it.state == "duplicate":
        return "duplicate"
    if it.state == "info":
        return "info"
    if it.state == "review":
        return "review"
    if it.state == "scheduled":
        return "scheduled"
    if it.state == "booked":
        return "booked"
    if it.state == "escalated":
        return "escalated"
    if it.state == "transferred":
        return "transferred"
    return "queue"


def template(it: WorkItem, pins: PinnedPlaybooks, items: dict[str, WorkItem] | None = None,
             history: dict | None = None, today: dt.date | None = None) -> tuple[str, str, tuple[str, ...]]:
    """(kind, English text, strings any rewrite must keep verbatim)."""
    pb = pins.get(it.svc)
    kind = kind_of(it)
    label = it.svc if it.svc and not it.svc.startswith("NSR") else None
    where = f" at {it.address}" if it.address else ""
    owner = it.owner or (pb.owner[0] if pb and pb.owner else "the city")
    keep: list[str] = []
    date = fmt_date(it.scheduled_for)
    due = fmt_date(it.due)
    if kind == "scheduled" and pb and pb.mode == "appointment":
        keep.append(date)
        text = f"Your large-item pickup{where} is booked for {date}."
    elif kind == "scheduled":
        keep.append(date)
        if pb and pb.mode == "inspection":
            text = (f"An inspector is scheduled to visit{where} on {date}. If a violation is found, the "
                    "property owner is given time to correct it")
            if it.follow_up:
                fu = fmt_date(it.follow_up)
                keep.append(fu)
                text += f", and a follow-up inspection is planned for {fu}"
            text += "."
        elif it.sweep_n > 1:
            text = (f"A crew is scheduled to clear this area{where} on {date}, together with "
                    f"{it.sweep_n - 1} other nearby report{'s' if it.sweep_n > 2 else ''} of the same problem.")
        else:
            text = f"A {owner} crew is scheduled to work on your {label + ' ' if label else ''}report{where} on {date}."
        if pb and pb.close == "handoff":
            text += f" The job has been passed to {owner}'s work order system."
            keep.append(owner)
    elif kind == "booked":
        keep.append(date)
        text = f"Your large-item pickup{where} is booked for {date}."
    elif kind == "escalated":
        keep.append(owner)
        text = (f"This needs prompt attention, so it has been passed to a supervisor at {owner} to arrange "
                "the work as soon as possible.")
    elif kind == "transferred":
        keep += [owner] + ([due] if due else [])
        text = (f"Your {label + ' ' if label else ''}report{where} is the responsibility of {owner}. We have sent it to them"
                + (f"; their target is {due}." if due else "."))
    elif kind == "duplicate":
        other = (items or {}).get(it.duplicate_of or "")
        oref = other.rid if other else (it.duplicate_of or "an earlier report")
        keep.append(oref)
        text = (f"We already have an open report of this nearby ({oref}). Yours has been added to it, so "
                "the crew sees both.")
    elif kind == "info":
        text = f"This question was answered on the call; no work order is needed."
    elif kind == "review":
        text = f"We have your report{where}. A dispatcher is reviewing it before it is assigned."
    else:  # in the queue
        text = f"Your {label + ' ' if label else ''}report{where} is in the {owner} queue."
        if due and today and it.due < today:
            # Honest about lateness: say it is past target and why it is not on tomorrow's routes.
            keep.append(due)
            text += (f" It is past its target date ({due}). It was not on the next day's routes because the "
                     "crews' shifts were full; it stays in line by priority and age.")
        elif due:
            keep.append(due)
            text += f" The target for requests like this is {due}."
        h = (history or {}).get(it.svc or "") if pb and pb.close == "resolution" else None
        if h and h.get("p50") is not None and h.get("n", 0) >= 30:
            text += f" Of the closed cases of this kind in our records, half took {int(h['p50'])} days or less."
        keep.append(owner)
    return kind, text, tuple(k for k in keep if k)


def make_note(it: WorkItem, pins: PinnedPlaybooks, items=None, history=None, today: dt.date | None = None) -> Note:
    kind, text, keep = template(it, pins, items, history, today)
    return Note(ref=it.ref, rid=it.rid, lang="en", kind=kind, text=text, template=text, must_keep=keep,
                header=f"Request {it.rid}")


def check(text: str, note: Note, lang: str, scheduled_for: dt.date | None = None,
          due: dt.date | None = None, follow_up: dt.date | None = None) -> str:
    """'' if the rewrite may be shown, else the reason it may not."""
    if not text or len(text) > 700:
        return "empty or too long"
    keep = list(note.must_keep)
    if lang != "en":  # dates must appear in the target language's form instead
        for d in (scheduled_for, due, follow_up):
            if d is not None:
                en, local = fmt_date(d, "en"), fmt_date(d, lang)
                keep = [local if k == en else k for k in keep]
    missing = [k for k in keep if k not in text]
    if missing:
        return "dropped: " + "; ".join(missing)
    numbers = set(re.findall(r"\d+", " ".join(keep) + " " + note.template))
    new = [n for n in re.findall(r"\d+", text) if n not in numbers]
    if new:
        return "added numbers not in the facts: " + ", ".join(sorted(set(new)))
    low = text.lower()
    done = [w for w in DONE_WORDS.get(lang, ()) + DONE_WORDS["en"] if re.search(rf"\b{re.escape(w)}\b", low)]
    if done:
        return "claims the work is done: " + ", ".join(done)
    return ""


async def polish(notes: list[tuple[Note, WorkItem]], chat, lang: str = "en") -> list[Note]:
    """One model call rewrites several notes; each rewrite is checked and
    falls back to its template if it fails."""
    if not notes:
        return []
    if lang not in LANGS:
        raise ValueError(f"language must be one of {list(LANGS)}")
    ids = [n.ref for n, _ in notes]
    payload = []
    for n, it in notes:
        facts = {"note": n.template, "keep_exactly": list(n.must_keep)}
        if lang != "en":  # only the dates this note states -- offering others invites the model to add them
            dates = {fmt_date(d, "en"): fmt_date(d, lang) for d in (it.scheduled_for, it.due, it.follow_up) if d}
            dates = {en: local for en, local in dates.items() if en in n.template}
            if dates:
                facts["dates_in_" + LANGS[lang].lower()] = dates
        payload.append({"id": n.ref, **facts})
    schema = {"type": "object", "required": ["notes"], "additionalProperties": False, "properties": {"notes": {
        "type": "array", "minItems": len(ids), "maxItems": len(ids), "items": {
            "type": "object", "required": ["id", "text"], "additionalProperties": False,
            "properties": {"id": {"type": "string", "enum": ids}, "text": {"type": "string", "maxLength": 600}}}}}}
    msgs = [{"role": "system", "content": (
        f"You rewrite status updates from Louisville Metro 311 to the residents who reported a problem. Write in "
        f"{LANGS[lang]}, warm and plain, at most three sentences each. Keep every request number, agency name and "
        "date exactly as given" + (" (use the translated date strings provided)" if lang != "en" else "")
        + ". Do not add numbers, times, promises or details that are not in the note. Never say the problem is "
        "fixed, repaired or resolved: the note says when work is planned, not that it is done. "
        "Reply with JSON only: {\"notes\": [{\"id\": \"...\", \"text\": \"...\"}]}")},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    res = await chat(msgs, format=schema, think=False, options=POLISH_OPTIONS)
    got = {x.get("id"): x.get("text", "") for x in (res.json().get("notes") or [])}
    out = []
    for n, it in notes:
        text = (got.get(n.ref) or "").strip()
        why = check(text, n, lang, it.scheduled_for, it.due, it.follow_up)
        out.append(Note(ref=n.ref, rid=n.rid, lang=lang, kind=n.kind, text=text if not why else n.template,
                        template=n.template, by="template" if why else "model", check=why,
                        rejected=text if why else "", must_keep=n.must_keep,
                        header=("Solicitud " if lang == "es" else "Request ") + n.rid))
    return out
