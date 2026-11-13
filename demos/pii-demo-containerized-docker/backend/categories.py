"""
The one vocabulary every detector, policy, report and the frontend agree on.

Detectors speak their own label sets (GLiNER2 has 42 labels, the rules have
their own names, the LLM is free-form), so each one maps onto these ids before
a span is stored. A policy then decides per id whether it is redacted, sent to
a human, or kept; a category a policy does not list falls to that policy's
`default` (always redact in the shipped presets), so a new id here fails
closed until someone gives it a rule.
"""

# id -> (human label, colour group, placeholder used in "category label" mode)
CATEGORIES: dict[str, tuple[str, str, str]] = {
    "PERSON":          ("Person name",          "name",      "[NAME]"),
    "EMAIL":           ("Email address",        "contact",   "[EMAIL]"),
    "PHONE":           ("Phone / fax number",   "contact",   "[PHONE]"),
    "ADDRESS":         ("Street address",       "location",  "[ADDRESS]"),
    "LOCATION":        ("City / sub-state place", "location", "[LOCATION]"),
    "STATE":           ("State / region",       "location",  "[STATE]"),
    "COUNTRY":         ("Country",              "location",  "[COUNTRY]"),
    "ZIP":             ("Postal code",          "location",  "[ZIP]"),
    "DOB":             ("Date of birth",        "date",      "[DOB]"),
    "DATE":            ("Date tied to a person", "date",     "[DATE]"),
    "AGE":             ("Age over 89",          "date",      "[AGE]"),
    "SSN":             ("Social Security number", "gov",     "[SSN]"),
    "GOV_ID":          ("Government / tax ID",  "gov",       "[GOV_ID]"),
    "PASSPORT":        ("Passport number",      "gov",       "[PASSPORT]"),
    "DRIVERS_LICENSE": ("Driver's license",     "gov",       "[DL]"),
    "LICENSE":         ("Certificate / license number", "gov", "[LICENSE]"),
    "NPI":             ("Provider NPI",         "gov",       "[NPI]"),
    "CREDIT_CARD":     ("Payment card",         "finance",   "[CARD]"),
    "ACCOUNT":         ("Bank / account number", "finance",  "[ACCOUNT]"),
    "ROUTING":         ("Bank routing number",  "finance",   "[ROUTING]"),
    "MRN":             ("Medical record number", "health",   "[MRN]"),
    "HEALTH_PLAN":     ("Health plan / member ID", "health", "[MEMBER_ID]"),
    "SPECIAL":         ("Special-category data", "health",   "[SENSITIVE]"),
    "CASE_NUMBER":     ("Case / incident number", "record",  "[CASE_NO]"),
    "EMPLOYEE_ID":     ("Employee ID",          "record",    "[EMPLOYEE_ID]"),
    "STUDENT_ID":      ("Student ID",           "record",    "[STUDENT_ID]"),
    "RECORD_ID":       ("Other unique ID",      "record",    "[ID]"),
    "BADGE":           ("Badge number",         "record",    "[BADGE]"),
    "VEHICLE_ID":      ("Vehicle plate / VIN",  "record",    "[VEHICLE]"),
    "DEVICE_ID":       ("Device serial",        "record",    "[DEVICE]"),
    "IP":              ("IP address",           "digital",   "[IP]"),
    "URL":             ("Web address",          "digital",   "[URL]"),
    "SECRET":          ("Credential / secret",  "digital",   "[SECRET]"),
    "ORGANIZATION":    ("Employer / school / org", "quasi",  "[ORG]"),
    "QUASI":           ("Other quasi-identifier", "quasi",   "[DETAIL]"),
    "SIGNATURE":       ("Signature",            "visual",    "[SIGNATURE]"),
    "PHOTO":           ("Photo / face",         "visual",    "[PHOTO]"),
    "HANDWRITING":     ("Handwriting / stamp",  "visual",    "[MARK]"),
}

def label(cat: str) -> str:
    return CATEGORIES.get(cat, (cat, "quasi", f"[{cat}]"))[0]


def placeholder(cat: str) -> str:
    return CATEGORIES.get(cat, (cat, "quasi", f"[{cat}]"))[2]


def as_table() -> list[dict]:
    return [{"id": k, "label": v[0], "group": v[1], "placeholder": v[2]} for k, v in CATEGORIES.items()]
