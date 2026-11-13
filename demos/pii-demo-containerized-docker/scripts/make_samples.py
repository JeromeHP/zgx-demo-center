#!/usr/bin/env python3
"""
Generate the demo's scenario documents and their ground truth, deterministically.

    python3 scripts/make_samples.py          # writes samples/ and samples/expected/

Every person, number, address and organisation here is invented. Phone numbers
use the 555-01xx range reserved for fiction; emails use example.* domains.
Check digits (NPI, card) are computed, not typed, so the checksum detectors
see what real documents would give them.

Ground truth (samples/expected/<id>.json) lists each value with what the
policy expects: "redact" (leaving it is a leak), "either" (a defensible
judgement call either way), or "keep" (redacting it is over-redaction).
scripts/eval_pii.py scores runs against these files.

Needs PyMuPDF, python-docx and Pillow (all in the container image).
"""

from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "samples"

from backend.detectors.patterns import luhn_ok  # noqa: E402


def luhn_complete(prefix: str) -> str:
    for d in "0123456789":
        if luhn_ok(prefix + d):
            return prefix + d
    raise ValueError(prefix)


def npi_complete(nine: str) -> str:
    for d in "0123456789":
        if luhn_ok("80840" + nine + d):
            return nine + d
    raise ValueError(nine)


NPI = npi_complete("146755238")
CARD = luhn_complete("471628105523883")
CARD_FMT = " ".join(CARD[i:i + 4] for i in range(0, 16, 4))

# -- scenario content -------------------------------------------------------

HEALTHCARE = {
    "title": "MERCY VALLEY MEDICAL CENTER",
    "subtitle": "Discharge Summary",
    "fields": [
        ("Patient", "Josephine Adele Marchetti"), ("MRN", "MRN-2024-882714"),
        ("DOB", "05/18/1957"), ("Age", "67"),
        ("Admitted", "03/02/2024"), ("Discharged", "03/09/2024"),
        ("Address", "7742 Fair Oaks Boulevard, Carmichael, CA 95608"),
        ("Phone", "(916) 555-0142"), ("Email", "josie.marchetti@example.com"),
        ("SSN", "551-32-8847"), ("Member ID", "BSC-4471882-A (Blue Shield of California)"),
        ("Attending", f"Dr. Rajesh Krishnamurthy, MD (NPI: {NPI})"),
    ],
    "sections": [
        ("Hospital course",
         "Mrs. Marchetti, a retired school librarian, presented with substernal chest pain. Troponin was "
         "elevated and the ECG showed ST elevation in the anterior leads. She underwent PCI with a "
         "drug-eluting stent to the proximal LAD on 03/03/2024. Diagnosis: acute anterior myocardial "
         "infarction (I21.09)."),
        ("Discharge medications",
         "Aspirin 81 mg daily; clopidogrel 75 mg daily; atorvastatin 80 mg nightly; metoprolol succinate "
         "25 mg daily."),
        ("Social history",
         "Lives with her husband, Anthony Richard Marchetti, who will assist with care. Her daughter, Elena "
         "Marchetti-Ruiz, is a respiratory therapist at Sutter Roseville and is the secondary contact at "
         "(916) 555-0187."),
        ("Follow-up",
         "Cardiology clinic with Dr. Krishnamurthy on 03/23/2024; call (916) 555-0100 with questions. "
         "Patient portal: https://portal.mercyvalley.example/u/jmarchetti. Implantable loop recorder, "
         "serial ILR-55K-20931."),
    ],
    "footer": "Electronically signed: R. Krishnamurthy, MD   03/09/2024 14:22",
}
HEALTHCARE_TRUTH = {
    "redact": ["Josephine Adele Marchetti", "Marchetti", "MRN-2024-882714", "05/18/1957", "03/02/2024",
               "03/09/2024", "03/03/2024", "03/23/2024", "7742 Fair Oaks Boulevard", "Carmichael", "95608",
               "(916) 555-0142", "josie.marchetti@example.com", "551-32-8847", "BSC-4471882-A",
               "Anthony Richard Marchetti", "Elena Marchetti-Ruiz", "(916) 555-0187",
               "https://portal.mercyvalley.example/u/jmarchetti", "ILR-55K-20931"],
    "either": ["Rajesh Krishnamurthy", "Krishnamurthy", NPI, "(916) 555-0100", "Sutter Roseville",
               "MERCY VALLEY MEDICAL CENTER", "retired school librarian",
               "respiratory therapist", "Blue Shield of California", "CA", "67", "Josephine", "Elena", "Anthony"],
    "keep": ["acute anterior myocardial infarction", "clopidogrel", "atorvastatin", "I21.09", "substernal chest pain"],
}

SLED_TRUTH = {
    "redact": ["Tyler Bressler", "Tyler", "Bressler", "JC-2022-55918", "06/22/2016", "Kevin Darryl Bressler",
               "11/03/1979", "CO-2018-445672", "(720) 555-0133", "Angela Marie Thornton", "Thornton",
               "(303) 555-0198", "angela.thornton@example.com", "892 Wadsworth Blvd", "80214", "2023-DR-04417",
               "speech-language impairment"],
    "either": ["Donna Vasquez", "Vasquez", "CDE-T-88214", "(303) 555-0161", "donna.vasquez@jvsd.example.org",
               "Jonah Feld", "Feld", "Priya Natarajan", "Natarajan", "Lakewood Heights Elementary",
               "4520 West Colfax Avenue", "80215", "Lakewood", "10/14/2024", "CDE-IR-2024-03392", "Room 14",
               "Apt 4", "IEP", "Jefferson Valley School District", "Kevin", "Angela", "CO", "Grade 2"],
    "keep": ["front office", "pickup line"],
}

FEDERAL = {
    "title": "BACKGROUND INVESTIGATION",
    "subtitle": "Summary of Findings",
    "fields": [
        ("Case File", "FC-2024-08817 (Tier 3)"),
        ("Investigator", "Special Agent Marisol Ortega, Badge FI-2290"),
        ("Subject", "Robert James Whitfield"), ("DOB", "03/15/1982"), ("SSN", "298-44-6173"),
        ("Place of birth", "Dayton, Ohio"),
        ("Residence", "1847 Sycamore Terrace, Apt 12B, Springfield, VA 22153 (since 06/2019)"),
        ("Phone", "(202) 555-0174"), ("Email", "robert.whitfield@example.gov"),
        ("Employee ID", "FEA-2019-44281 (GS-13 Program Analyst, Federal Energy Agency)"),
        ("Passport No.", "567812349 (expires 08/2031)"),
    ],
    "sections": [
        ("Financial review",
         f"Credit report shows a $47,250 balance on Visa card {CARD_FMT}. Checking account 004417889921 at "
         "routing number 021000021. No delinquencies in the last 7 years."),
        ("Family and references",
         "Spouse: Catherine Marie Whitfield, SSN 412-67-5598, DOB 07/29/1984. Neighbor Harold Fenske, "
         "(703) 555-0148, was interviewed on 11/02/2024 and described Mr. Whitfield as reliable and discreet. "
         "Subject reported recurring contact with Lena Kovac, a Croatian national he met at a 2023 energy "
         "conference in Zagreb."),
        ("Technical",
         "e-QIP was submitted from IP address 203.0.113.45. Vehicle: 2021 Subaru Outback, Virginia plate "
         "UXR-4471, VIN 4S4BTANC5M3152077."),
    ],
    "footer": "Prepared for adjudication. Handle as Controlled Unclassified Information.",
}
FEDERAL_TRUTH = {
    "redact": ["Robert James Whitfield", "Whitfield", "03/15/1982", "298-44-6173", "1847 Sycamore Terrace", "22153",
               "(202) 555-0174", "robert.whitfield@example.gov", "FEA-2019-44281", "567812349", CARD_FMT,
               "004417889921", "Catherine Marie Whitfield", "412-67-5598", "07/29/1984", "Harold Fenske", "Fenske",
               "(703) 555-0148", "Lena Kovac", "203.0.113.45", "UXR-4471", "4S4BTANC5M3152077"],
    "either": ["Marisol Ortega", "Ortega", "FI-2290", "FC-2024-08817", "Dayton", "Ohio", "Springfield", "VA",
               "Apt 12B", "06/2019", "08/2031", "021000021", "$47,250", "11/02/2024", "Federal Energy Agency",
               "Zagreb", "Croatian", "GS-13 Program Analyst", "Robert", "Catherine", "Lena", "Kovac", "Virginia",
               "2021 Subaru Outback", "Subaru Outback", "2023"],
    "keep": ["Tier 3", "7 years"],
}

CJIS = {
    "title": "RIDGEVIEW POLICE DEPARTMENT",
    "subtitle": "Incident Report",
    "fields": [
        ("Incident #", "24-118842"), ("Date/Time", "09/27/2024 22:15"),
        ("Offense", "Burglary - residential (forced entry)"),
        ("Reporting Officer", "Sgt. Dana Whitlock, Badge #4471"),
        ("VICTIM", "Marcus T. Reyes"), ("DOB", "02/14/1991"),
        ("Address", "1180 Kipling Street, Ridgeview, CO 80033"), ("Phone", "(720) 555-0193"),
        ("SUSPECT", "Brandon Lee Cooper"), ("DOB", "08/30/1997"),
        ("DL", "CO 09-123-4567"), ("SID", "CO-1188421"),
        ("Vehicle", "gray 2016 Honda Civic, CO plate BXR-2219"),
        ("WITNESS", "Ana Lucia Ferreira"), ("Phone", "(303) 555-0177"),
    ],
    "sections": [
        ("Narrative",
         "On 09/27/2024 at approximately 22:15 hours, Reyes reported a forced entry at his residence. Witness "
         "Ferreira observed a gray Honda Civic leave the alley behind the residence. Officers located the "
         "vehicle at 23:40 near Kipling St and W 6th Ave; Cooper was detained, and a laptop (serial "
         "C02XK1JHJG5H) belonging to Reyes was recovered from the rear seat."),
    ],
    "footer": "Reporting officer signature:",
}
CJIS_TRUTH = {
    "redact": ["Marcus T. Reyes", "Reyes", "02/14/1991", "1180 Kipling Street", "80033", "(720) 555-0193",
               "Brandon Lee Cooper", "Cooper", "08/30/1997", "CO 09-123-4567", "CO-1188421", "BXR-2219",
               "Ana Lucia Ferreira", "Ferreira", "(303) 555-0177", "C02XK1JHJG5H"],
    "either": ["Dana Whitlock", "Whitlock", "4471", "24-118842", "09/27/2024", "Ridgeview", "Kipling St",
               "W 6th Ave", "gray 2016 Honda Civic", "Honda Civic", "CO", "Marcus", "Brandon", "Ana Lucia",
               "22:15", "23:40", "RIDGEVIEW POLICE DEPARTMENT"],
    "keep": ["forced entry", "rear seat"],
    "visual": ["signature"],
}

GDPR_TRUTH = {
    "redact": ["Katarina Lindqvist", "Lindqvist", "NL-48213", "1988-04-09", "Bergstraße 41", "10115",
               "k.lindqvist@nordhaven.example.de", "katlind88@example.net", "+49 30 5557 8812",
               "DE89 3704 0044 0532 0130 00", "65 929 970 489", "Jörg Brandt", "Brandt", "multiple sclerosis",
               "ver.di", "Lutheran", "Ines Hoffmann", "Tomasz Nowak"],
    "either": ["Berlin", "Germany", "HR-GR-2024-117", "14 October 2024", "2 September 2024", "21 October 2024",
               "Hamburg", "Nordhaven Logistics GmbH", "4417", "neurologist", "team-lead promotion", "Katarina",
               "Hoffmann", "Nowak", "Jörg", "trade union", "faith"],
    "keep": ["works council", "three years"],
}


# -- renderers ----------------------------------------------------------------

CSS = """
body { font-family: sans-serif; font-size: 10.5pt; color: #111; }
h1 { font-size: 15pt; margin: 0; letter-spacing: 0.5pt; }
h2 { font-size: 12pt; margin: 2pt 0 8pt 0; color: #333; font-weight: normal; }
h3 { font-size: 11pt; margin: 10pt 0 3pt 0; border-bottom: 0.6pt solid #888; }
table { border-collapse: collapse; width: 100%; }
td { padding: 2pt 6pt 2pt 0; vertical-align: top; }
td.k { font-weight: bold; width: 26%; color: #222; }
p { margin: 0 0 5pt 0; line-height: 1.35; }
p.f { margin: 0 0 2pt 0; }
.foot { margin-top: 14pt; font-size: 9.5pt; color: #333; }
"""


def _html(spec: dict) -> str:
    # One field per line: PyMuPDF's HTML layout does not honour table column
    # widths, and overlapping columns would make the samples unreadable.
    rows = "".join(f'<p class="f"><b>{k}:</b> {v}</p>' for k, v in spec["fields"])
    secs = "".join(f"<h3>{h}</h3><p>{t}</p>" for h, t in spec["sections"])
    return (f"<h1>{spec['title']}</h1><h2>{spec['subtitle']}</h2>{rows}{secs}"
            f'<p class="foot">{spec["footer"]}</p>')


def _plain(spec: dict) -> str:
    lines = [spec["title"], spec["subtitle"], ""]
    lines += [f"{k}: {v}" for k, v in spec["fields"]]
    for h, t in spec["sections"]:
        lines += ["", h, t]
    lines += ["", spec["footer"]]
    return "\n".join(lines)


def text_pdf(spec: dict) -> bytes:
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_htmlbox(pymupdf.Rect(54, 50, 558, 750), _html(spec), css=CSS)
    doc.set_metadata({"author": "Records Office", "title": spec["subtitle"], "creator": "make_samples.py"})
    return doc.tobytes(garbage=3, deflate=True)


def scanned_pdf(spec: dict, seed: int = 7) -> bytes:
    """Render the page, then degrade it the way a desk scanner does: grey cast,
    a fraction of a degree of skew, sensor noise. Then sign it by hand. The
    resulting PDF has no text layer at all."""
    import pymupdf
    from PIL import Image, ImageDraw, ImageFilter
    rnd = random.Random(seed)
    src = pymupdf.open("pdf", text_pdf(spec))
    pix = src[0].get_pixmap(dpi=200, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
    draw = ImageDraw.Draw(img)
    # where the footer "Reporting officer signature:" ended up
    hits = src[0].search_for("Reporting officer signature:",   # "ffi" is a ligature in this font
                             flags=pymupdf.TEXTFLAGS_SEARCH & ~pymupdf.TEXT_PRESERVE_LIGATURES)
    sx, sy = (hits[0].x1 * 200 / 72 + 30, hits[0].y0 * 200 / 72) if hits else (700, 1600)
    pts, x = [], sx
    for i in range(28):
        x += rnd.randint(10, 22)
        pts.append((x, sy + 18 + rnd.randint(-26, 26) * (1 if i % 2 else -1)))
    draw.line(pts, fill=40, width=5, joint="curve")
    draw.line([(sx + 10, sy + 52), (x - 30, sy + 44)], fill=60, width=3)
    img = img.rotate(0.35, resample=Image.BICUBIC, fillcolor=255)
    noise = Image.effect_noise(img.size, 18)
    img = Image.blend(img, noise, 0.06).point(lambda v: min(255, int(v * 0.97 + 6)))
    img = img.filter(ImageFilter.GaussianBlur(0.4))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=buf.getvalue())
    return doc.tobytes(garbage=3, deflate=True)


def sled_docx() -> tuple[bytes, str]:
    from docx import Document
    from docx.shared import Pt
    d = Document()
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10.5)
    sec = d.sections[0]
    sec.header.paragraphs[0].text = "CONFIDENTIAL - Education record of Tyler Bressler (FERPA)"
    sec.footer.paragraphs[0].text = "Jefferson Valley School District - Office of Student Services"
    d.add_heading("Jefferson Valley School District", level=1)
    d.add_heading("Student Incident Report", level=2)
    lines = [
        "Report #CDE-IR-2024-03392        Date of incident: 10/14/2024",
        "School: Lakewood Heights Elementary, 4520 West Colfax Avenue, Lakewood, CO 80215",
        "Reported by: Principal Donna Vasquez (Employee ID CDE-T-88214), (303) 555-0161, donna.vasquez@jvsd.example.org",
    ]
    for ln in lines:
        d.add_paragraph(ln)
    t = d.add_table(rows=4, cols=2)
    t.style = "Light Grid Accent 1"
    for i, (k, v) in enumerate([("Student", "Tyler Bressler"), ("Student ID", "JC-2022-55918"),
                                ("Date of birth", "06/22/2016"), ("Grade", "Grade 2 (Room 14, Mr. Jonah Feld)")]):
        t.cell(i, 0).text, t.cell(i, 1).text = k, v
    d.add_heading("Narrative", level=3)
    p = d.add_paragraph("At 2:40 PM, Kevin Darryl ")
    r = p.add_run("Bressler")          # split across runs on purpose: the old demo leaked these
    r.italic = True
    p.add_run(" (DOB 11/03/1979, Driver License CO-2018-445672, phone (720) 555-0133) arrived at the front "
              "office demanding to take Tyler home. Office records show that Tyler's mother, Angela ")
    r = p.add_run("Marie Thornton")
    r.bold = True
    p.add_run(", holds sole custody under Court Order #2023-DR-04417. Ms. Thornton (phone (303) 555-0198, email "
              "angela.thornton@example.com, 892 Wadsworth Blvd, Apt 4, Lakewood, CO 80214) was called and arrived "
              "at 3:05 PM. Mr. Bressler left before officers arrived.")
    d.add_paragraph("Tyler has an IEP for a speech-language impairment; counselor Ms. Priya Natarajan met with him "
                    "after the incident.")
    d.add_heading("Follow-up", level=3)
    d.add_paragraph("Safety plan updated. Front office staff were briefed on the custody order. Mr. Feld will walk "
                    "Tyler to the pickup line until further notice.")
    d.core_properties.author = "Donna Vasquez"
    buf = io.BytesIO()
    d.save(buf)
    from backend.documents import load
    return buf.getvalue(), load("x.docx", buf.getvalue()).text


def gdpr_docx() -> tuple[bytes, str]:
    from docx import Document
    from docx.shared import Pt
    d = Document()
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10.5)
    d.sections[0].header.paragraphs[0].text = "Nordhaven Logistics GmbH - HR - Confidential"
    d.add_heading("HR Case Note", level=1)
    for ln in ["Case reference: HR-GR-2024-117        Date: 14 October 2024",
               "Employee: Katarina Lindqvist, Employee No. NL-48213, born 1988-04-09",
               "Home address: Bergstraße 41, 10115 Berlin, Germany",
               "Work email: k.lindqvist@nordhaven.example.de - Private email: katlind88@example.net",
               "Mobile: +49 30 5557 8812",
               "Payroll IBAN: DE89 3704 0044 0532 0130 00 - Tax ID: 65 929 970 489"]:
        d.add_paragraph(ln)
    d.add_heading("Summary of grievance", level=2)
    p = d.add_paragraph("Ms. Lindqvist states that she was passed over for the team-lead promotion after telling "
                        "her manager, Jörg ")
    r = p.add_run("Brandt")
    r.bold = True
    p.add_run(", about her multiple sclerosis diagnosis and her membership in the ver.di trade union. She also "
              "reports that Mr. Brandt made remarks about her Lutheran faith during a team meeting on 2 September 2024.")
    d.add_paragraph("She asked for flexible hours on the advice of her neurologist, Dr. Ines Hoffmann. Colleague "
                    "Tomasz Nowak (extension 4417) confirmed the remark about her faith.")
    d.add_heading("Next steps", level=2)
    d.add_paragraph("The works council has been informed. A hearing is scheduled for 21 October 2024 at the Hamburg "
                    "office. Records are retained for three years under the company retention policy.")
    d.core_properties.author = "HR Business Partner"
    buf = io.BytesIO()
    d.save(buf)
    from backend.documents import load
    return buf.getvalue(), load("x.docx", buf.getvalue()).text


SCENARIOS = [
    {"id": "healthcare", "title": "Hospital discharge summary", "industry": "Healthcare", "policy": "hipaa",
     "file": "healthcare_discharge.pdf", "format": "PDF",
     "blurb": "Patient, family and clinician details woven through clinical notes. Every date tied to the "
              "stay is an identifier under Safe Harbor; the attending's name is a judgement call."},
    {"id": "sled", "title": "School incident report", "industry": "K-12 / SLED", "policy": "ferpa",
     "file": "school_incident.docx", "format": "DOCX",
     "blurb": "A custody dispute at pickup. Student and family identity must go; school staff acting in "
              "their role are for a human to decide. Names are split across Word formatting runs."},
    {"id": "federal", "title": "Background investigation", "industry": "Federal", "policy": "general",
     "file": "background_investigation.pdf", "format": "PDF",
     "blurb": "A clearance file with the subject, spouse, references and a foreign contact, plus card, "
              "account, passport, plate and VIN."},
    {"id": "cjis", "title": "Police incident report (scanned)", "industry": "Law enforcement", "policy": "cjis",
     "file": "police_incident_scanned.pdf", "format": "Scanned PDF", "scanned": True,
     "blurb": "A scan with no text layer and a handwritten signature: OCR reads it, the vision model "
              "finds the signature, and the black boxes land on the image itself."},
    {"id": "gdpr", "title": "EU HR grievance note", "industry": "Enterprise (EU)", "policy": "gdpr",
     "file": "hr_grievance.docx", "format": "DOCX",
     "blurb": "Article 9 special-category data written as prose: a diagnosis, a union, a faith. Detectors "
              "miss it; the agent's own read has to catch it."},
]


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "expected").mkdir(exist_ok=True)
    built = {
        "healthcare": (text_pdf(HEALTHCARE), _plain(HEALTHCARE), HEALTHCARE_TRUTH),
        "sled": (*sled_docx(), SLED_TRUTH),
        "federal": (text_pdf(FEDERAL), _plain(FEDERAL), FEDERAL_TRUTH),
        "cjis": (scanned_pdf(CJIS), _plain(CJIS), CJIS_TRUTH),
        "gdpr": (*gdpr_docx(), GDPR_TRUTH),
    }
    for sc in SCENARIOS:
        data, text, truth = built[sc["id"]]
        (OUT / sc["file"]).write_bytes(data)
        for bucket in ("redact", "either", "keep"):
            for v in truth.get(bucket, []):
                if v not in text:
                    raise SystemExit(f"{sc['id']}: ground-truth value {v!r} ({bucket}) is not in the document text")
        exp = {"id": sc["id"], "policy": sc["policy"], "source_text": text,
               **{k: truth.get(k, []) for k in ("redact", "either", "keep", "visual")}}
        (OUT / "expected" / f"{sc['id']}.json").write_text(json.dumps(exp, indent=2, ensure_ascii=False) + "\n",
                                                            encoding="utf-8")
        print(f"  {sc['file']:34} {len(data):>8,} bytes   {len(truth['redact'])} must-redact values")
    (OUT / "scenarios.json").write_text(json.dumps({"scenarios": SCENARIOS}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
