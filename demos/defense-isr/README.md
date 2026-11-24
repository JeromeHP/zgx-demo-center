# Multi-Domain ISR Analyst

One vision-language model reads an image the way each service would. Drop in a photo of a ship, an
aircraft or a ground vehicle; on **Auto** the model decides which it is and hands the image to that
branch's profile, which sets the operating areas, the platforms an analyst there expects, the report
sections, the threat scale and the recommended actions. Everything runs on the device: **qwen2.5vl:7b**
in host Ollama, a thin FastAPI container on **:8093**.

This demo replaces two older ones: **Maritime Surveillance** (vLLM + Qwen3-VL-8B FP8 on :8000, a
3–5 minute cold start) and **NAWSCL aircraft classification** (this directory's ancestor). Maritime's
operating areas, threat rules and recommendations became the Navy profile; NAWSCL's ranges and
platforms became the Air profile.

## The profiles

| Profile | Domain | Report reads like | Scale |
|---|---|---|---|
| **Navy** — Maritime Surface Surveillance | maritime | surface-contact report: vessel type, nationality, deck, activity, heading | Threat level NONE → CRITICAL |
| **Air** — Range Surveillance, NAWS China Lake | air | range-safety report: manned/unmanned, airframe, flight status, payload | Range-safety risk NONE → HIGH |
| **Army** — Ground Vehicle Identification | ground | vehicle class, armament, mobility, formation | Threat level NONE → CRITICAL |
| **Coast Guard** — Maritime Law Enforcement & SAR | maritime | smuggling and fisheries indicators, search-and-rescue cues | Enforcement priority NONE → CRITICAL |

Navy and Coast Guard share the maritime domain on purpose. Auto sends a vessel to Navy; one click on
**Re-run as → Coast Guard** reads the same photo for a different mission. It's the clearest way to show
that the profile, not the model, carries the mission context.

The Air profile is framed as a **joint** test range (China Lake hosts Navy, Marine Corps and Air Force
aircraft), which resolves the old demo's open item about Navy branding on Air Force platforms.

## How a run works

1. **Route (Auto only).** One short call: `DOMAIN: MARITIME | AIR | GROUND | NONE` and a one-line reason.
   The reply is parsed strictly. Two domains at once, or no `DOMAIN:` line, counts as *unreadable*,
   which is distinct from the model saying `NONE`. Either way no branch report is written, and the page
   says so and offers the profiles. The desert-dunes control sample exists to show this.
2. **Report.** The chosen profile's prompt asks for its fields plus `THREAT_LEVEL`, `CONFIDENCE` and one
   `RECOMMENDATION`. The descriptions of each line are kept separate from the answer template; with
   `KEY: <description>` lines the 7B model copied the descriptions back as answers.
3. **Check.** The server does not take the model's threat level on trust:
   - The level must be exactly one of the profile's levels. Off the scale, missing, or two at once → the
     profile's keyword rules decide.
   - The rules are a **floor**. If the model's own observations trigger a higher level than it gave
     (seen live: PAYLOAD "bombs", reason "unarmed", level LOW), the level is raised and the report says
     why. Rules never lower the model's level.
   - Each profile's first rule is its *friendly* rule and lists the branch's own platforms, so a U.S.
     destroyer the model rated NONE is not raised to HIGH on the word "destroyer".
   - Matching is negation-aware per clause ("no signs of distress" does not match *distress*), fields are
     clause-separated, and a rule can name the fields it reads. The Coast Guard life-at-risk rule only
     reads the SAR and activity fields.
   - An answer that is mostly its own description echoed back is blanked before any rule sees it.

   The report's threat block shows which one decided: **Model** or **Profile rules**.
4. **Position.** A random point inside the selected area, with bearing and distance from the area's
   centre. It is always labelled **synthetic**. Nothing about position is inferred from the image.

## Measured accuracy

`scripts/eval_samples.py` runs every bundled sample through Auto and through its suggested profile
against a live server, and writes `reports/eval_<UTC>.json`. Latest run, `reports/eval_20261124T170524Z.json`
(qwen2.5vl:7b, Ollama 0.40.16, temperature 0; two consecutive runs gave identical results):

| | Result |
|---|---|
| Domain routing (Auto) | **13 / 13**, including the no-platform control |
| Platform named correctly (suggested profile) | **10 / 12** |
| Threat level raised by the profile rules | 1 / 12 (MQ-9: its report mentions possible stores) |
| Time per Auto run, warm | 3.4–4.4 s (two calls); one-call manual runs 2.7–3.8 s |

The two misses are honest model limits, and the expected answers were not loosened to hide them:
- **Army convoy:** JLTVs and medium tactical trucks, named "Armored Multi-Purpose Vehicle (AMPV)".
- **Go-fast:** an aerial view of a seized go-fast, named "Small motorized boat". The law-enforcement
  read still flags it for smuggling, and the level is HIGH.

Other things a presenter should know:
- The model mixes up closely related airframes (MQ-1 vs MQ-9, F-35A vs F-35C) when markings are not
  visible.
- It rated the Coast Guard's own cutter MEDIUM under the Coast Guard profile. The friendly rule only
  stops the rules raising a level; it never lowers what the model said.
- Results are stable run to run at temperature 0, but not bit-identical in every server state.

Re-run the eval after changing the model, a profile or a prompt, and update this table.

## Adding a profile

Add `backend/profiles/<id>.json` (copy the closest existing one) and its id to `ORDER` in
`backend/profiles.py`. `profiles.validate()` runs at startup and in `tests/test_isr_demo.py`. It rejects
a rule level that is not on the profile's scale, a rule reading a field that does not exist, a missing
recommendation for a level, and so on. If the new profile is a new domain, add it to `DOMAIN_DEFAULT` and
to the routing prompt in `backend/analysis.py`. Add a sample or two to `sample-images/samples.json` and
re-run the eval.

## Run it

From the launcher: **Multi-Domain ISR Analyst → Load Demo**. By hand:

```bash
ollama pull qwen2.5vl:7b          # ~6 GB, once
cd ~/demos/defense-isr
./start.sh --build -d             # first time / after backend changes (backend is baked into the image)
./start.sh -d                     # otherwise; frontend/ and sample-images/ are mounted read-only
docker compose down               # stop
python3 scripts/eval_samples.py   # score the samples against the running demo
```

API: `GET /api/health`, `GET /api/profiles`, `GET /api/samples`, `GET /api/metrics`, and
`POST /api/analyze` (multipart: `image` **or** `sample_id`; `profile` = `auto` | `navy` | `air` | `army` |
`uscg`; optional `area`, `custom_instructions`).

## Files

```
backend/main.py          API, routing flow, report assembly
backend/analysis.py      prompts, parsing, threat decision, synthetic position (no I/O)
backend/profiles.py      profile loader and validator
backend/profiles/*.json  navy, air, army, uscg
backend/ollama_client.py shared Ollama adapter + token ledger for the chrome
frontend/                index.html, app.js, app.css (shared ZGX chrome injected by scripts/sync_ui.py)
sample-images/           13 public-domain photos, samples.json, CREDITS.md
scripts/eval_samples.py  live accuracy check
reports/                 eval results
```

## Credits and notices

- Built on Curtis Burkhalter's `Fed-air-ballistics-identification-containerized` (the NAWSCL demo) and
  his Maritime Surveillance demo, both vendored into this kit and ported from vLLM to a thin Ollama
  client.
- Sample images: public-domain U.S. government photos from Wikimedia Commons; see
  `sample-images/CREDITS.md`. That status does not imply endorsement of this demo by any service or
  agency.
- All positions are synthetic, and every report carries an `UNCLASSIFIED // FOR DEMONSTRATION PURPOSES
  ONLY` banner. The demo is a capability illustration, not a targeting or intelligence tool.
