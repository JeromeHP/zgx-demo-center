# PII Redaction Agent

An AI agent redacts a document the way a records officer would. It reads the document, picks the
regulation, finds every identifier, attacks its own work, and stops to ask a human about the
judgement calls. You get the redacted file back, plus an audit report that cites the rule behind
every redaction. Everything runs on the AI station: one local model, nothing sent anywhere.

> Replaces the earlier two-model comparison (stock Qwen2.5-32B vs. a fine-tuned Qwen2.5-32B,
> ~40 GB). On the same five documents the fine-tune leaked 15 must-redact values in 10 runs; the
> agent leaked none in 15 (see **Measured results**).

## What the audience sees

1. **Pick a document.** There are five scenarios (healthcare, K-12, federal, a scanned police report,
   EU HR), or you can bring your own PDF, Word, text or image file (see **Your own documents**).
2. **Press Run.** The timeline fills in live:
   - **Plan.** The agent classifies the document and chooses HIPAA, FERPA, CJIS, GDPR or NIST, and
     says why.
   - **Rules & checksums.** SSNs, Luhn-valid cards, NPIs, routing numbers, IBANs, dates and labelled IDs.
   - **GLiNER2 PII model.** A 300M-parameter span detector running on CPU, tuned for recall.
   - **Contextual read.** The agent's own pass for what detectors miss: relatives, employers, and
     Art. 9 data written as prose ("her multiple sclerosis diagnosis", "the ver.di union").
   - **Visual inspection** (scanned pages). The vision model finds signatures and photos.
   - **Adjudicate.** The agent confirms or questions findings, e.g. "the attending physician is
     not a patient identifier".
   - **Adversarial verify.** The agent re-reads its own redacted text looking for what still
     identifies someone.
   - **Human review.** Only the uncertain items, once, at the end.
3. **The result.** You get the redacted file, an output check (the file is read back and none of the
   removed values are still there) and an audit report.

Click any highlight to override it. Select text to redact something the agent missed.

### Your own documents

There are two ways in, both under **Or use your own** on the setup page:

- **Use a document once.** Click or drop a file on the dashed card. It is used for that run only,
  held in memory, and never written to disk.
- **Add to My documents.** Saves one or more files on this machine for reuse, for example a
  customer's sample set loaded before a meeting. They appear as cards (× removes one). They live in
  `my-documents/` next to `docker-compose.yml`, so you can also copy files in or delete them from the
  host. The folder is git-ignored and is the container's only read-write mount.

Accepted: PDF (text or scanned), DOCX, TXT, PNG, JPG, up to 15 MB each.

**Redactions look like:** `█████` gives solid black boxes. `[NAME]` gives the same black boxes with
the category written in white, sized to fit. A box too narrow for a readable label stays plain black.
In Word and text output the label replaces the text.

## How it works

```
 browser (/app/)  ── SSE timeline, review, downloads ──┐
                                                       ▼
 FastAPI :8000 (this container) ─────────────────────────────────────────────────────────┐
   agent/orchestrator.py   tool loop: qwen3.6 picks the next tool; gated finish; fallback │
   agent/tools.py          set_plan · run_rules · run_ner · contextual_scan ·            │
                           inspect_page_visual · list_findings · adjudicate · verify ·   │
                           request_review · finish                                       │
   detectors/patterns.py   regex + checksums (Luhn, NPI, ABA, IBAN, SSN rules)           │
   detectors/ner.py        GLiNER2-PII on CPU (models/gliner2-pii, mounted read-only)    │
   documents.py            PDF / DOCX / TXT / image in; true redaction out; OCR (Tesseract)│
   spans.py, policies/     the routing rules and the five policy presets                 │
   report.py               masked audit report                                           │
 ────────────────────────────────────────────────────────────────────────────────────────┘
                                                       │ native /api/chat (tools, format, think)
                                                       ▼
                                     host Ollama :11434 — qwen3.6:35b (shared with Grant Machine)
```

### Models

| Role | Model | Licence | Where | Size |
|---|---|---|---|---|
| Agent, contextual read, verifier, vision | `qwen3.6:35b` (Qwen3.6-35B-A3B MoE) | Apache-2.0 | host Ollama, GPU | 22 GB, shared with Grant Machine |
| Span detector | `fastino/gliner2-privacy-filter-PII-multi` | Apache-2.0 | container, CPU | 1.2 GB |
| OCR for scanned pages | Tesseract 5 (via PyMuPDF) | Apache-2.0 | container, CPU | apt package |

Why this stack:

- **One general model, not a fine-tune.** A current mid-size MoE with tool calling and vision
  reads policy text and adjudicates better than a single-prompt fine-tune, and it doesn't break when
  the prompt changes.
- **A small specialist detector** gives exact character offsets and high recall. Its model card
  reports ~0.35 precision; the agent supplies the judgement that fixes that.
- **Rules** are exact where formats carry checksums.
- **Swap points.** To change the agent, set `OLLAMA_MODEL` (`qwen3.8:27b` is a dense alternative
  already on the box). To change the detector, edit `NerDetector` in `detectors/ner.py`;
  `openai/privacy-filter` (1.4B, Apache-2.0) is the obvious alternative, though it only has 8 labels.

### Safety design

These rules live in code (`spans.py`, `agent/tools.py`), not in a prompt:

- **Every detector hit starts as REDACT.** It goes to review only if the policy calls its category a
  judgement call or the detector was unsure.
- **The agent can add caution, never remove it.** A "keep" it proposes on a category the policy
  redacts goes to a human. Only a human can un-redact.
- **Hands-free mode fails closed.** After the countdown, every open item is redacted, including the
  ones the agent wanted to keep.
- **Finish is gated.** It is refused until the plan, rules, NER, contextual read, visual inspection
  (scanned pages) and verify have all run on the latest findings, and no review item is open.
- **Fallback.** If the model is unreachable or runs out of turns, a fixed pipeline completes the run,
  and the timeline says so.
- **The output is read back.** The redacted file is extracted again, OCR included, and checked for
  every removed value. A failure says *do not release*.
- **True redaction.** PDF text under a box is deleted, scanned pixels are destroyed, DOCX text is
  replaced inside its runs (names split across bold/italic runs included), and document metadata is
  scrubbed.
- **The audit report never contains raw values.** Values are masked, and the agent's own free-text
  reasons are scrubbed too. Hashes were rejected: an SSN's hash is reversible by brute force.
- **Nothing is written to disk unless you choose to save it.** Uploads and results live in memory
  for the last ten runs. Only files added to My documents are stored, in the git-ignored
  `my-documents/` folder.

### Policy presets (`backend/policies/*.json`)

| Preset | Cites | Notable rules |
|---|---|---|
| HIPAA Safe Harbor | 45 CFR §164.514(b)(2) | All 18 identifiers. Every date tied to the patient (not just DOB). Clinicians go to review. Clinical content and the state are kept. |
| FERPA | 34 CFR §99.3 | Student and family identity, plus linkable details (IEP, custody order). School officials go to review. |
| CJIS | CJIS Security Policy §4.3 | Victims, witnesses and suspects; plates, VINs, serials. Officers and incident numbers go to review. |
| GDPR | Art. 4(1), Art. 9(1) | Everyone's personal data, including Art. 9 special categories written as prose. |
| General PII | NIST SP 800-122 §2.1 | Linked and linkable information. Officials go to review. |

Citations are given at section level. Check them against the current regulation text before quoting
them to a customer.

## Measured results

Measured on the ZGX Nano (GB10), all five scenarios, hands-free, policy preset per scenario.
`python3 scripts/eval_pii.py --reps N --label <name>` reproduces this, and the report lands in
`reports/`.

<!-- results:begin -->
Measured 2026-11-12. Ground truth lists 93 must-redact values across the five documents.

| | Old demo: fine-tuned Qwen2.5-32B (`/mask_pii`) | PII Redaction Agent: qwen3.6:35b |
|---|---|---|
| Runs | 10 (5 scenarios × 2) | 15 (5 scenarios × 3) |
| **Must-redact values leaked** | **15** | **0** |
| Leak-free runs | 4 / 10 (healthcare and CJIS only) | 15 / 15 |
| What it missed | student and family names, a reference's name, bare surnames, a disability, Art. 9 prose (diagnosis, union, faith) | nothing; mean precision 0.98 (min 0.96) |
| Scanned page | given clean text, no OCR needed | real scan: OCR, vision, image redaction |
| Median time per document | 91 s | 63 s (range 44–104 s) |
| Models on disk | ~40 GB (two 32B models) | 1.2 GB own + 22 GB shared with Grant Machine |

The agent finished on its own in all 15 runs; the fixed-pipeline fallback never fired. With
policy **Auto**, it chose the expected regulation for all five documents
(`reports/eval_nano-auto_*.json`).

Reports: `reports/eval_legacy_*.json` (old demo) and `reports/eval_nano_*.json` (agent).

**Re-checked 2026-11-13 on a newer model build.** Installing Wildfire History Atlas re-pulls
`qwen3.6:35b`, and the registry had a newer build (digest `096fdbd02fe6` → `a7eb95c53bcf`). On the
new build, with policy Auto, one run per scenario: 0 leaks in 5 runs, the expected regulation
chosen on all five, no fallbacks, median 70 s (`reports/eval_newmodel-check_*.json`). Any install
that runs `ollama pull qwen3.6:35b` can change the model under this demo. Re-run
`scripts/eval_pii.py` after one.
<!-- results:end -->

## Install and run

The Demo Center launcher installs and launches it (card: **PII Redaction Agent**, port 8000,
`/app/`). By hand:

```bash
python3 _dl_models.py              # GLiNER2 detector -> models/gliner2-pii (~1.2 GB)
ollama pull qwen3.6:35b            # skipped by the installer if Grant Machine already pulled it
./start.sh --build                 # http://<host>:8000/app/
```

| Variable (docker-compose.yml) | Default | Meaning |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3.6:35b` | The agent. No `num_ctx` is sent, so it shares Grant Machine's resident copy. |
| `PII_DETECTOR_PATH` | `/app/models/gliner2-pii` | GLiNER2 weights (read-only mount) |
| `PII_AGENT_THINK` | `1` | Show the agent's reasoning (`0` is faster, but there is less to watch) |
| `PII_AGENT_MAX_TURNS` | `20` | Agent turns before the fixed pipeline takes over |
| `PII_LLM_DEADLINE_S` | `180` | Wall-clock cap per model call |

`?run=<id>` on the page URL opens a run directly, so you can watch it from a second screen.

## Presenter script (about 5 minutes)

1. **Open with the healthcare card, policy Auto, Pause for me.** "This discharge summary has a
   patient, her husband, her daughter, her doctor and a dozen dates. Watch it decide what HIPAA
   actually requires."
2. **While it runs, point at the plan card.** It chose Safe Harbor on its own. Then point at the
   counters: rules catch what has a checksum, the small model catches names, and the agent catches
   *"her daughter is a respiratory therapist at Sutter Roseville"*.
3. **Verify.** "Now it attacks its own redaction."
4. **Review pauses on the attending physician.** Click **Keep**. "A clinician's name isn't a patient
   identifier, but the agent can't make that call alone. You can."
5. **Result.** Download the PDF, show the black boxes, then open the audit CSV. "Every line cites
   the rule, and the report itself has no PII in it."
6. **Second run: the scanned police report, Hands-free.** OCR reads a page with no text layer, the
   vision model finds the signature, and the boxes land on the image itself.
7. **Close with GDPR.** "The diagnosis, the union and the faith are prose, not fields. No pattern
   finds those."

Talking points:

- **Data sovereignty.** Documents, model and audit trail never leave the device. Air-gap capable
  after install.
- **Agentic, but bounded.** The agent chooses its steps; code guarantees it cannot skip verification
  or silently release anything.
- **Human in the loop where it matters.** One review round, only for the judgement calls, with the
  agent's recommendation and reason attached.
- **Compliance evidence.** The audit report gives rule citations, who decided each item, and
  reviewer agreement.

## Development

```bash
cd demos
python3 -m pytest tests/test_pii_*.py -q        # no model needed: inference is injected
python3 pii-demo-containerized-docker/scripts/make_samples.py   # regenerate scenarios + ground truth
python3 pii-demo-containerized-docker/scripts/eval_pii.py --reps 3 --label nano
python3 pii-demo-containerized-docker/scripts/eval_pii.py --legacy --label old   # old /mask_pii API
```

PDF and OCR tests need PyMuPDF and Tesseract, which the container image has. Run the full suite
there with:

`docker exec pii-masking-demo python -m pytest ...`

**PyMuPDF is pinned to 1.28.2.** 2.1 shifts every glyph after a redaction ~10pt left, sliding
neighbouring words under the black box. A regression test guards this.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Readiness shows "qwen3.6:35b not pulled" | `ollama pull qwen3.6:35b` |
| "PII detector: weights not installed" | `python3 _dl_models.py`, then restart the container |
| "OCR unavailable" | Rebuild the image (`docker compose build`): Tesseract is installed there |
| Timeline shows "Fixed pipeline takes over" | The model was unreachable or ran out of turns. Output is still produced and checked, but check Ollama. |
| No **Add to My documents** button | The `my-documents/` folder isn't mounted. Launch from the launcher or `./start.sh`; both create it first. |
| Health check fails while :8000 answers | Another demo (maritime/pharmacy) holds :8000. Stop it from the launcher. |

Original fine-tuning demo by Curtis Burkhalter (HP); rebuilt as an agent in November 2026.
