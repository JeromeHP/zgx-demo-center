"""How the triage agent compares with what the city actually did.

"Agreement with the city's label", never "accuracy": the filed type is one
call-taker's choice, and a disagreement is sometimes the agent being right
(a dead tree on a lawn filed as Trees is, by the city's own definitions,
Exterior). There is no ground truth at all for priority or duplicates, so
neither is scored.

  type agreement     blind requests: the agent's type == the filed type
                     (top-2 also counts the agent's alternative)
  routing agreement  requests where the city recorded an agency: that agency
                     is among the owners of the type the agent routed to
"""

from __future__ import annotations

from collections import Counter

from backend.agent.session import Session


def compute(s: Session) -> dict:
    blind = agree = top2 = 0
    confusions: Counter = Counter()
    routed_known = routed_agree = 0
    by_state: Counter = Counter()
    p1 = hazards = 0
    secs = [b["seconds"] for b in s.batches if b.get("seconds")]
    for ref in s.arrivals:
        it = s.items[ref]
        if it.state == "new":
            continue
        by_state[it.state] += 1
        p1 += it.priority == "P1"
        hazards += bool(it.hazards)
        tv = it.triage or {}
        truth = s.truth.get(ref)
        if it.blind and tv.get("by") == "llm":
            blind += 1
            if tv.get("type") == it.svc_filed:
                agree += 1
            else:
                confusions[(it.svc_filed, tv.get("type"))] += 1
            if tv.get("type") == it.svc_filed or tv.get("alt_type") == it.svc_filed:
                top2 += 1
        if truth and truth.agency:
            pb = s.pins.get((tv.get("type") if tv.get("by") == "llm" else None) or it.svc)
            if pb:
                routed_known += 1
                routed_agree += truth.agency in pb.owner
    pct = lambda a, b: round(100 * a / b, 1) if b else None  # noqa: E731
    return {
        "processed": s.processed, "of": len(s.arrivals), "llm": s.llm_items, "rules": s.rules_items,
        "type_blind_n": blind, "type_agree": agree, "type_agree_pct": pct(agree, blind),
        "type_top2_pct": pct(top2, blind),
        "routing_n": routed_known, "routing_agree": routed_agree, "routing_agree_pct": pct(routed_agree, routed_known),
        "lanes": dict(by_state), "p1": p1, "with_hazards": hazards,
        "top_disagreements": [{"filed": a, "agent": b, "n": n} for (a, b), n in confusions.most_common(5)],
        "llm_seconds_per_request": round(sum(secs) / max(1, s.llm_items), 2) if secs else None,
        "batches": len(s.batches), "model_down": s.model_down,
    }
