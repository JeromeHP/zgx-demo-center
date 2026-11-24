"""State and private funders: the institution's state, where to look, and what may be proposed.

The guarantees are the federal ones carried over to a source with no catalogue id:

  - the state comes from the institution's documents, not the model's inference;
  - the state's name may leave the device, and nothing finer than the state does;
  - a non-federal recommendation names a programme on a page the run actually fetched;
  - with a state known, the run cannot finish without looking past the federal catalogue.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest
import yaml

from app.agent.state import CitationCheckRecord, DraftVersion, ProposedOpportunity, RunState
from app.agent.tools import ToolContext, execute_tool
from app.discovery import GrantsGovClient, StateDirectory, US_STATES, WebResearch, canonical_state
from app.discovery.state_sources import KINDS
from app.discovery.web import html_to_markdown
from app.egress import EgressGuard, SessionCorpus, TermValidator, Vocabulary
from app.packet import render_packet_pdf

REPO_ROOT = Path(__file__).resolve().parents[1]
VOCAB_DIR = REPO_ROOT / "data" / "vocabulary"
SOURCES = REPO_ROOT / "data" / "state_funding" / "sources.yaml"
SEEDS = sorted((REPO_ROOT / "data" / "seeds").glob("*.yaml"))

PROGRAM_PAGE = """<html><head><title>APUC | North Dakota Department of Agriculture</title></head><body>
<nav>menu</nav>
<h1>Agricultural Products Utilization Commission (APUC)</h1>
<p>The APUC grant program funds Basic and Applied Research into new uses of agricultural products.</p>
<p>Applications are due on or before March 2, 2027. Awards of up to $150,000.</p>
</body></html>"""

SEARCH_PAYLOAD = {"errorcode": 0, "data": {"hitCount": 0, "oppHits": []}}


class _Events:
    def __init__(self) -> None:
        self.emitted: list[tuple[str, dict]] = []

    def emit(self, name, payload):
        self.emitted.append((name, payload))

    def names(self):
        return [n for n, _ in self.emitted]


@pytest.fixture(scope="module")
def vocab() -> Vocabulary:
    return Vocabulary.load(VOCAB_DIR)


@pytest.fixture(scope="module")
def directory() -> StateDirectory:
    return StateDirectory.load(SOURCES)


def _handler(request: httpx.Request) -> httpx.Response:
    if "grants.gov" in request.url.host:
        return httpx.Response(200, json=SEARCH_PAYLOAD)
    return httpx.Response(200, html=PROGRAM_PAGE, headers={"content-type": "text/html"})


def _ctx(tmp_path: Path, *, handler=_handler, with_profile: bool = True, docs: dict[str, str] | None = None):
    vault = tmp_path / "vault"
    vault.mkdir()
    for name, text in (docs if docs is not None else {
        "inst-profile.md": "---\ntitle: Profile\n---\nA public system serving North Dakota and the northern plains.\n",
    }).items():
        (vault / name).write_text(text, encoding="utf-8")

    corpus = SessionCorpus.from_dir(vault)
    guard = EgressGuard(Vocabulary.load(VOCAB_DIR), corpus, client=httpx.Client(transport=httpx.MockTransport(handler)))
    state = RunState(run_id="st1", mode="discover", scope="quick")
    if with_profile:
        state.drafts["institution_profile"] = [
            DraftVersion(version=1, text="Precision agriculture [[inst-profile]].", citations=["[[inst-profile]]"])
        ]
        state.citation_checks["institution_profile"] = [CitationCheckRecord(version=1, passed=True)]
    events = _Events()
    ctx = ToolContext(
        settings=None, llm=None, vault_dir=vault, index=None, state=state,
        event_bus=events, runtime_dir=tmp_path, playbook="discovery",
        grants=GrantsGovClient(guard),
        web=WebResearch(guard, session_dir=tmp_path / "web", searxng_url=""),
        state_directory=StateDirectory.load(SOURCES),
    )
    return ctx, events


def _fetch(ctx, url="https://www.ndda.nd.gov/apuc") -> str:
    out = execute_tool(ctx, "fetch_url", {"url": url})
    assert not out.get("error"), out
    return out["doc_id"]


def _web_proposal(**overrides):
    args = {
        "title": "Agricultural Products Utilization Commission",
        "funder": "North Dakota Department of Agriculture",
        "funder_type": "state",
        "fit_rationale": "Supports the sensing network's applied agricultural research [[inst-profile]].",
        "confidence": "medium",
    }
    args.update(overrides)
    return args


# -- what may leave the device ---------------------------------------------------


@pytest.mark.parametrize("state", US_STATES)
def test_every_state_name_may_leave_as_a_search_term(vocab, state):
    assert TermValidator(vocab, SessionCorpus()).validate(state).allowed, state


@pytest.mark.parametrize("term", ["tn", "nd", "shelby county", "memphis", "fargo", "Grier Falls"])
def test_nothing_finer_than_a_state_may_leave(vocab, term):
    """Postal codes, counties and cities are not on the list. A state reveals the state."""
    assert not TermValidator(vocab, SessionCorpus()).validate(term).allowed, term


@pytest.mark.parametrize("term", ["community foundation", "private foundation", "philanthropy",
                                  "higher education commission", "state agency"])
def test_generic_names_for_non_federal_funders_may_leave(vocab, term):
    assert TermValidator(vocab, SessionCorpus()).validate(term).allowed, term


def test_a_state_name_in_the_uploads_still_leaves_but_the_sentence_around_it_does_not(vocab):
    corpus = SessionCorpus()
    corpus.add_text("Sablecreek serves North Dakota and the northern plains through four campuses.")
    v = TermValidator(vocab, corpus)
    assert v.validate("North Dakota").allowed
    assert not v.validate("North Dakota and the northern plains").allowed


def test_a_state_plus_field_query_passes_every_payload_layer(vocab):
    corpus = SessionCorpus()
    corpus.add_text("Our sensing network serves North Dakota working lands.")
    sent = []

    def handler(request):
        sent.append(str(request.url))
        return httpx.Response(200, json={"results": []})

    guard = EgressGuard(vocab, corpus, client=httpx.Client(transport=httpx.MockTransport(handler)),
                        trusted_endpoints=["http://127.0.0.1:8096"])
    web = WebResearch(guard, searxng_url="http://127.0.0.1:8096")
    out = web.search(["north dakota", "agriculture"])
    assert not out.get("error"), out
    assert out["query_sent"] == "north dakota agriculture"
    assert out["rejected_terms"] == []
    assert len(sent) == 1


# -- the curated directory ------------------------------------------------------------

_AGGREGATORS = ("grantwatch", "instrumentl", "thegrantportal", "grantsoffice", "grantedai", "grantsights",
                "insidephilanthropy", "ambrook")


def test_the_directory_is_keyed_by_real_state_names(directory):
    assert directory.by_state, "sources.yaml should load"
    for state in directory.by_state:
        assert canonical_state(state) == state, state


def test_every_source_is_an_https_funder_page_the_guard_will_fetch(directory):
    for src in directory.all_sources():
        url = urlparse(src.url)
        assert url.scheme == "https", src.url
        assert not url.query, f"{src.url}: a query string would be scanned as outbound text"
        assert not any(a in url.netloc for a in _AGGREGATORS), f"{src.url} is an aggregator, not the funder"
        assert src.kind in KINDS, (src.url, src.kind)
        assert src.funder and src.funds and src.applicants, src.url
        if not src.fetchable:
            assert src.note, f"{src.url}: say why it cannot be read"


def test_every_shipped_institution_has_somewhere_readable_to_look(directory):
    for seed_path in SEEDS:
        state = (yaml.safe_load(seed_path.read_text(encoding="utf-8")) or {})["institution"]["state"]
        readable = [s for s in directory.lookup(state) if s.fetchable]
        assert len(readable) >= 3, f"{seed_path.name}: {state} has only {len(readable)} readable source(s)"


# -- list_state_funders ---------------------------------------------------------------


def test_listing_a_state_returns_readable_pages_and_names_the_blocked_ones(tmp_path):
    ctx, events = _ctx(tmp_path)
    out = execute_tool(ctx, "list_state_funders", {"state": "michigan"})
    assert out["state"] == "Michigan"
    assert out["sources"] and all(s["url"].startswith("https://") for s in out["sources"])
    assert any(b["funder"] == "Michigan Health Endowment Fund" for b in out["cannot_be_read_from_here"])
    assert "cannot propose them" in out["note"]
    assert ctx.state.nonfederal_lookups == 1
    assert "state_funders_listed" in events.names()


def test_a_state_with_no_curated_sources_points_at_web_search(tmp_path):
    ctx, _ = _ctx(tmp_path)
    out = execute_tool(ctx, "list_state_funders", {"state": "Wyoming"})
    assert out["sources"] == [] and "search_web" in out["note"]
    assert ctx.state.nonfederal_lookups == 1, "an honest look that finds nothing still counts"


def test_a_region_is_not_a_state(tmp_path):
    ctx, _ = _ctx(tmp_path)
    out = execute_tool(ctx, "list_state_funders", {"state": "Mid-South"})
    assert out["error"] == "unknown_state"
    assert ctx.state.nonfederal_lookups == 0


# -- the state comes from the documents -----------------------------------------------


def test_the_profile_records_a_state_its_documents_name(tmp_path):
    ctx, events = _ctx(tmp_path, with_profile=False)
    out = execute_tool(ctx, "draft_profile", {
        "text": "Serves North Dakota [[inst-profile]].", "search_terms": ["precision agriculture"],
        "state": "north dakota"})
    assert out["state"] == "North Dakota" and "state_error" not in out
    assert ctx.state.institution_state == "North Dakota"
    assert dict(events.emitted)["profile_drafted"]["state"] == "North Dakota"


def test_the_profile_refuses_a_state_inferred_from_a_region(tmp_path):
    """'Northern plains' might be Montana. The model does not get to decide."""
    ctx, _ = _ctx(tmp_path, with_profile=False)
    out = execute_tool(ctx, "draft_profile", {
        "text": "Serves the northern plains [[inst-profile]].", "search_terms": [], "state": "Montana"})
    assert "does not appear" in out["state_error"]
    assert ctx.state.institution_state == ""
    assert out["version"] == 1, "the profile itself is still saved"


def test_a_fetched_page_is_not_evidence_of_where_the_institution_is(tmp_path):
    ctx, _ = _ctx(tmp_path, with_profile=False, docs={
        "inst-profile.md": "A public college in the Mid-South.\n",
        "web-tn-gov-1234abcd.md": "---\nsource_url: https://www.tn.gov/x\n---\nTennessee grant programs.\n",
    })
    out = execute_tool(ctx, "draft_profile", {"text": "x [[inst-profile]]", "search_terms": [], "state": "Tennessee"})
    assert "state_error" in out


# -- propose_web_opportunity -----------------------------------------------------------


def test_a_web_opportunity_on_a_fetched_page_is_accepted_with_the_pages_own_url(tmp_path):
    ctx, events = _ctx(tmp_path)
    doc_id = _fetch(ctx)
    out = execute_tool(ctx, "propose_web_opportunity", _web_proposal(
        doc_id=doc_id, deadline="March 2, 2027", award_amount="$150,000"))
    assert out["accepted"] is True, out
    p = ctx.state.proposals[0]
    assert p.source == "web" and p.funder_type == "state" and p.source_doc_id == doc_id
    assert p.url == "https://www.ndda.nd.gov/apuc"
    assert p.close_date == "March 2, 2027" and p.award_ceiling == "$150,000"
    assert dict(events.emitted)["opportunity_proposed"]["source"] == "web"


def test_a_passed_deadline_is_accepted_but_cannot_go_out_looking_current(tmp_path, monkeypatch):
    """A live Harrow Creek run recommended 'begin immediately' on a May deadline in November."""
    import app.agent.tools as tools_mod

    class _Nov(tools_mod.date):
        @classmethod
        def today(cls):
            return cls(2027, 3, 15)

    monkeypatch.setattr(tools_mod, "date", _Nov)
    ctx, _ = _ctx(tmp_path)
    doc_id = _fetch(ctx)
    out = execute_tool(ctx, "propose_web_opportunity", _web_proposal(doc_id=doc_id, deadline="March 2, 2027"))
    assert out["accepted"] is True and out["deadline_passed"] is True
    assert "do not tell anyone to apply" in out["note"]
    p = ctx.state.proposals[0]
    assert p.deadline_passed is True
    assert p.concerns[0].startswith("The deadline on the page (March 2, 2027) has passed")


def test_a_future_or_undated_deadline_adds_no_concern(tmp_path, monkeypatch):
    import app.agent.tools as tools_mod

    class _Jan(tools_mod.date):
        @classmethod
        def today(cls):
            return cls(2027, 1, 10)

    monkeypatch.setattr(tools_mod, "date", _Jan)
    ctx, _ = _ctx(tmp_path)
    doc_id = _fetch(ctx)
    out = execute_tool(ctx, "propose_web_opportunity", _web_proposal(doc_id=doc_id, deadline="March 2, 2027"))
    assert out["accepted"] is True and "deadline_passed" not in out
    assert ctx.state.proposals[0].concerns == []


@pytest.mark.parametrize("text,expected", [
    ("May 15, 2026", (2026, 5, 15)),
    ("Dec. 18, 2026", (2026, 12, 18)),
    ("LOI January 15, 2027; full proposal March 2, 2027", (2027, 3, 2)),
    ("2027-05-31", (2027, 5, 31)),
    ("Open until 05/31/2027", (2027, 5, 31)),
    ("quarterly", None),
    ("Spring: LOI Jan 1-31", None),
])
def test_deadline_dates_are_read_the_way_pages_write_them(text, expected):
    from datetime import date

    from app.agent.tools import _latest_date_in

    assert _latest_date_in(text) == (date(*expected) if expected else None)


def test_cannot_propose_from_a_page_never_fetched(tmp_path):
    ctx, _ = _ctx(tmp_path)
    out = execute_tool(ctx, "propose_web_opportunity", _web_proposal(doc_id="web-ndda-nd-gov-deadbeef"))
    assert out["error"] == "page_not_fetched"
    assert not ctx.state.proposals


def test_cannot_propose_a_programme_the_page_does_not_name(tmp_path):
    ctx, _ = _ctx(tmp_path)
    doc_id = _fetch(ctx)
    out = execute_tool(ctx, "propose_web_opportunity", _web_proposal(
        doc_id=doc_id, title="North Dakota Precision Sensing Challenge Grant"))
    assert out["error"] == "title_not_on_page"


def test_a_one_word_title_is_too_vague_to_check(tmp_path):
    ctx, _ = _ctx(tmp_path)
    doc_id = _fetch(ctx)
    assert execute_tool(ctx, "propose_web_opportunity", _web_proposal(doc_id=doc_id, title="Grants"))["error"] == "title_too_vague"


@pytest.mark.parametrize("field,value", [("deadline", "April 15, 2027"), ("award_amount", "$500,000")])
def test_a_deadline_or_amount_must_be_on_the_page(tmp_path, field, value):
    ctx, _ = _ctx(tmp_path)
    doc_id = _fetch(ctx)
    out = execute_tool(ctx, "propose_web_opportunity", _web_proposal(doc_id=doc_id, **{field: value}))
    assert out["error"] == "figure_not_on_page"


def test_a_web_proposal_must_cite_its_evidence(tmp_path):
    ctx, _ = _ctx(tmp_path)
    doc_id = _fetch(ctx)
    out = execute_tool(ctx, "propose_web_opportunity", _web_proposal(doc_id=doc_id, fit_rationale="It fits."))
    assert out["error"] == "uncited_rationale"


def test_a_grants_gov_page_goes_through_the_catalogue_gate_instead(tmp_path):
    ctx, _ = _ctx(tmp_path)
    doc_id = _fetch(ctx, url="https://www.grants.gov/search-results-detail/1")
    out = execute_tool(ctx, "propose_web_opportunity", _web_proposal(doc_id=doc_id))
    assert out["error"] == "use_catalogue"


# -- the finish gate -------------------------------------------------------------------


def test_with_a_state_known_the_run_must_look_past_the_federal_catalogue(tmp_path):
    ctx, _ = _ctx(tmp_path)
    ctx.state.institution_state = "North Dakota"
    execute_tool(ctx, "search_grants", {"terms": ["precision agriculture"]})

    out = execute_tool(ctx, "finish", {"summary": "done"})
    assert out["accepted"] is False
    assert any("North Dakota" in m and "list_state_funders" in m for m in out["missing"])

    execute_tool(ctx, "list_state_funders", {"state": "North Dakota"})
    assert execute_tool(ctx, "finish", {"summary": "done"})["accepted"] is True


def test_a_web_search_attempt_counts_even_without_a_provider(tmp_path):
    ctx, _ = _ctx(tmp_path)
    ctx.state.institution_state = "North Dakota"
    execute_tool(ctx, "search_grants", {"terms": ["precision agriculture"]})
    assert execute_tool(ctx, "search_web", {"terms": ["north dakota"]})["error"] == "web_search_unavailable"
    assert execute_tool(ctx, "finish", {"summary": "done"})["accepted"] is True


def test_without_a_state_the_gate_is_unchanged(tmp_path):
    ctx, _ = _ctx(tmp_path)
    execute_tool(ctx, "search_grants", {"terms": ["precision agriculture"]})
    assert execute_tool(ctx, "finish", {"summary": "done"})["accepted"] is True


# -- fetching: refusals are not pages --------------------------------------------------


def test_a_refusal_page_is_never_registered_as_a_citable_document(tmp_path):
    ctx, _ = _ctx(tmp_path, handler=lambda r: httpx.Response(
        403, html="<html><head><title>Just a moment...</title></head><body>checking</body></html>",
        headers={"content-type": "text/html"}))
    out = execute_tool(ctx, "fetch_url", {"url": "https://www.example-funder.org/grants"})
    assert out["error"] == "http_error" and out["status"] == 403
    assert not ctx.web.fetched


def test_a_missing_page_says_not_to_guess_rather_than_blaming_the_funder(tmp_path):
    """A live run guessed a foundation URL, was told funders refuse automated clients,
    and fetched the same 404 three times."""
    ctx, _ = _ctx(tmp_path, handler=lambda r: httpx.Response(404, html="<html><body>Not found</body></html>",
                                                              headers={"content-type": "text/html"}))
    out = execute_tool(ctx, "fetch_url", {"url": "https://www.example-funder.org/grants/research-grants"})
    assert out["error"] == "not_found" and "Do not guess" in out["detail"]
    assert not ctx.web.fetched


def test_a_redirect_is_reported_with_where_it_goes(tmp_path):
    ctx, _ = _ctx(tmp_path, handler=lambda r: httpx.Response(
        301, headers={"location": "https://www.example-funder.org/grants/"}))
    out = execute_tool(ctx, "fetch_url", {"url": "https://www.example-funder.org/grants"})
    assert out["error"] == "redirected" and out["location"].endswith("/grants/")


def test_a_dropped_connection_is_reported_plainly(tmp_path):
    def reset(request):
        raise httpx.ConnectError("Connection reset by peer", request=request)

    ctx, _ = _ctx(tmp_path, handler=reset)
    out = execute_tool(ctx, "fetch_url", {"url": "https://www.example-funder.org/grants"})
    assert out["error"] == "fetch_failed"


def test_an_aspnet_page_wrapped_in_a_form_keeps_its_text():
    """ASP.NET and SharePoint put the whole body inside one <form>. Stripping <form>
    turned Maryland DNR's funding page into a single '!'."""
    _, md = html_to_markdown(
        '<html><body><form id="aspnetForm"><input type="hidden" value="VIEWSTATE">'
        "<h1>Funding Opportunities</h1><p>The Grants Gateway funds watershed restoration.</p>"
        "<button>Search</button></form></body></html>")
    assert "Grants Gateway funds watershed restoration" in md
    assert "VIEWSTATE" not in md and "Search" not in md


# -- persistence and the packet ----------------------------------------------------------


def test_an_older_proposal_without_the_new_fields_still_loads_as_federal():
    state = RunState.from_dict({"run_id": "old", "proposals": [{
        "opportunity_id": "324369", "number": "PD-20-144Y", "title": "Robotics"}]})
    p = state.proposals[0]
    assert p.source == "grants.gov" and p.funder_type == "federal"
    assert state.institution_state == "" and state.nonfederal_lookups == 0


def test_the_state_and_web_proposals_survive_a_round_trip():
    state = RunState(run_id="rt", mode="discover")
    state.institution_state, state.nonfederal_lookups = "New Mexico", 2
    state.proposals = [ProposedOpportunity(opportunity_id="web-x:annual-grants", number="", title="Annual Grants",
                                           source="web", funder_type="foundation", source_doc_id="web-x")]
    back = RunState.from_dict(state.to_dict())
    assert back.institution_state == "New Mexico" and back.nonfederal_lookups == 2
    assert back.proposals[0].source == "web" and back.proposals[0].funder_type == "foundation"


def test_the_packet_labels_a_state_opportunity_and_prints_its_page():
    from io import BytesIO

    from pypdf import PdfReader

    state = RunState(run_id="pk", mode="discover", status="completed")
    state.proposals = [ProposedOpportunity(
        opportunity_id="web-ndda:apuc", number="", title="Agricultural Products Utilization Commission",
        agency="North Dakota Department of Agriculture", url="https://www.ndda.nd.gov/apuc",
        fit_rationale="Fits [[inst-profile]].", confidence="medium", source="web", funder_type="state",
        award_ceiling="$150,000")]
    pdf = render_packet_pdf(state)
    text = " ".join(p.extract_text() or "" for p in PdfReader(BytesIO(pdf)).pages)
    assert "State" in text and "Agricultural Products Utilization Commission" in text
    assert "ndda.nd.gov" in text and "$150,000" in text
    assert "web-ndda:apuc" not in text, "the internal id is not a handle a person can use"


# -- finish: never refused over length ---------------------------------------------------


def _ready_to_finish(tmp_path, **kw):
    ctx, events = _ctx(tmp_path, **kw)
    execute_tool(ctx, "search_grants", {"terms": ["agriculture"]})
    return ctx, events


def test_the_finish_schema_has_no_hidden_length_limit():
    from app.agent.tools import TOOL_SCHEMAS

    finish = next(t for t in TOOL_SCHEMAS if t["function"]["name"] == "finish")
    assert "maxLength" not in finish["function"]["parameters"]["properties"]["summary"]
    assert "1,500" in finish["function"]["description"], "the model is told the target instead"


def test_a_long_summary_is_accepted_first_time(tmp_path):
    """All seven live runs had their first summary (1,547-4,207 chars) refused."""
    ctx, _ = _ready_to_finish(tmp_path)
    summary = ("Pursue the agriculture programmes first. " * 100).strip()   # ~4,100 chars
    out = execute_tool(ctx, "finish", {"summary": summary})
    assert out["accepted"] is True
    assert ctx.state.summary == summary and ctx.state.summary_trimmed is False


def test_an_enormous_summary_is_cut_at_a_paragraph_break_not_refused(tmp_path):
    from app.agent.tools import _SUMMARY_HARD_CAP

    ctx, _ = _ready_to_finish(tmp_path)
    para = "Pursue the agriculture programmes first. " * 20
    out = execute_tool(ctx, "finish", {"summary": "\n\n".join([para] * 12)})
    assert out["accepted"] is True and ctx.state.summary_trimmed is True
    assert len(ctx.state.summary) <= _SUMMARY_HARD_CAP and ctx.state.summary.endswith("first.")


# -- what could not be read: the harness's record, not the model's ----------------------


def test_a_refused_page_is_recorded_as_unreadable_with_its_reason(tmp_path):
    ctx, events = _ctx(tmp_path, handler=lambda r: httpx.Response(403, html="no", headers={"content-type": "text/html"}))
    execute_tool(ctx, "fetch_url", {"url": "https://www.example-funder.org/grants"})
    assert ctx.state.unreadable_sources == [{"url": "https://www.example-funder.org/grants",
                                             "funder": "www.example-funder.org",
                                             "reason": "refused automated access (HTTP 403)"}]
    assert "source_unreadable" in events.names()


def test_a_guessed_url_is_the_agents_mistake_not_an_unreadable_funder(tmp_path):
    ctx, _ = _ctx(tmp_path, handler=lambda r: httpx.Response(404, html="x", headers={"content-type": "text/html"}))
    execute_tool(ctx, "fetch_url", {"url": "https://www.example-funder.org/made-up"})
    assert ctx.state.unreadable_sources == []


def test_a_page_that_answers_on_retry_is_no_longer_unreadable(tmp_path):
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("reset", request=request)
        return _handler(request)

    ctx, _ = _ctx(tmp_path, handler=flaky)
    execute_tool(ctx, "fetch_url", {"url": "https://www.ndda.nd.gov/apuc"})
    assert len(ctx.state.unreadable_sources) == 1
    execute_tool(ctx, "fetch_url", {"url": "https://www.ndda.nd.gov/apuc"})
    assert ctx.state.unreadable_sources == []


def test_the_lists_blocked_funders_are_recorded_by_name(tmp_path):
    ctx, _ = _ctx(tmp_path)
    execute_tool(ctx, "list_state_funders", {"state": "Michigan"})
    names = {u["funder"] for u in ctx.state.unreadable_sources}
    assert {"Michigan Health Endowment Fund", "Michigan Economic Development Corporation"} <= names


# -- the summary is checked against the run's record ----------------------------------------


def test_statements_about_unreadable_pages_are_removed_not_refused(tmp_path):
    """Two live runs called pages unreadable that they had read, or that did not exist; and
    refusing those sentences cost three of four later runs a rewrite (one on step 59 of 60)."""
    ctx, _ = _ready_to_finish(tmp_path)
    out = execute_tool(ctx, "finish", {"summary": (
        "**Pursue first:** APUC.\n\n"
        "**Manual follow-up:**\n"
        "- Chesapeake Bay Trust returned HTTP 403\n"
        "- Several funders were flagged as unreadable\n\n"
        "The APUC cycle is quarterly. The ND Industrial Commission page could not be read. "
        "Please check these directly. Start with the March cycle.")})
    assert out["accepted"] is True and ctx.state.summary_check_refusals == 0
    assert ctx.state.summary == ("**Pursue first:** APUC.\n\n"
                                 "The APUC cycle is quarterly. Start with the March cycle.")
    assert ctx.state.summary_statements_removed == 4
    assert ctx.state.summary_unverified == []


def test_a_figure_problem_is_sent_back_once_then_accepted_and_flagged(tmp_path):
    ctx, _ = _ready_to_finish(tmp_path)
    out = execute_tool(ctx, "finish", {"summary": "Apply for up to $9.9 million."})
    assert out["accepted"] is False and "$9.9 million" in out["summary_problems"][0]
    out = execute_tool(ctx, "finish", {"summary": "Apply for up to $9.9 million."})
    assert out["accepted"] is True, "a second refusal could leave a shared demo's run incomplete"
    assert "$9.9 million" in ctx.state.summary_unverified[0]


def test_figures_the_run_never_saw_are_named(tmp_path):
    ctx, _ = _ready_to_finish(tmp_path)
    out = execute_tool(ctx, "finish", {"summary": (
        "Apply to NSF 27-999 for up to $7.5 million before April 9, 2027.")})
    assert out["accepted"] is False
    problems = " | ".join(out["summary_problems"])
    assert "27-999" in problems and "$7.5 million" in problems and "April 9, 2027" in problems


def test_figures_from_a_fetched_page_pass_in_any_notation(tmp_path):
    ctx, _ = _ready_to_finish(tmp_path)
    _fetch(ctx)   # the page says "March 2, 2027" and "$150,000"
    out = execute_tool(ctx, "finish", {"summary": "APUC: up to $150K, due Mar. 2, 2027. Serves 2026-2031 goals."})
    assert out["accepted"] is True and ctx.state.summary_unverified == []


def test_a_day_range_is_not_mistaken_for_an_identifier(tmp_path):
    ctx, _ = _ready_to_finish(tmp_path)
    out = execute_tool(ctx, "finish", {"summary": "Letters of intent are taken Jan 1-31 each year."})
    assert out["accepted"] is True


def test_on_the_last_step_a_flawed_summary_is_accepted_and_flagged(tmp_path):
    ctx, _ = _ready_to_finish(tmp_path)
    ctx.last_step = True
    out = execute_tool(ctx, "finish", {"summary": "Apply for $9.9 million."})
    assert out["accepted"] is True and out["summary_unverified"]


def test_the_packet_lists_what_could_not_be_read_and_what_the_summary_cannot_back():
    from io import BytesIO

    from pypdf import PdfReader

    state = RunState(run_id="pk2", mode="discover", status="completed", summary="Pursue APUC.")
    state.unreadable_sources = [{"url": "https://cbtrust.org/grants/", "funder": "Chesapeake Bay Trust",
                                 "reason": "refused automated access (HTTP 403)"}]
    state.summary_unverified = ["amount '$9.9 million' appears in nothing this run retrieved"]
    text = " ".join(p.extract_text() or "" for p in PdfReader(BytesIO(render_packet_pdf(state))).pages)
    assert "Could not be read from this device" in text and "Chesapeake Bay Trust" in text
    assert "does not support" in text and "$9.9 million" in text
