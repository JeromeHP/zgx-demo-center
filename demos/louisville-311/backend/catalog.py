"""The 311 service catalog: the modern request types, grouped for the map.

Louisville publishes ~55 request types (`service_name`). Each is assigned one
of a handful of groups, used for map colour and as a coarse filter. Older
types the eras A-D crosswalk cannot map land in "Other" until Phase 3 reviews
them.

NSR types are "non-service requests": questions answered on the call, logged
for counting and never closed. They have no location: the source puts every
one of them on the same placeholder point (see build_dataset.py).
"""

from __future__ import annotations

# Order is the legend order and the frontend's colour index. Keep "Other" last.
GROUPS: dict[str, tuple[str, ...]] = {
    "Solid waste": (
        "Large Item Appointment", "Solid Waste Container Request", "Solid Waste Missed Services",
        "Solid Waste Violation", "Trash", "Illegal Dumping", "Litter Issue",
    ),
    "Streets & traffic": (
        "Streets", "Traffic Signals", "Street Signs", "Sidewalks/Curbs", "Street Lights", "KYTC",
        "Bike Lane/Path", "Parking Concern", "Waiver Tow", "Street Meter", "Scooter Complaints",
    ),
    "Property & code": (
        "Exterior", "Interior", "High Weeds/Grass", "Zoning Concern", "Vehicle on Private Property",
        "Building Permits", "Business Concern", "Illegal Sign", "Graffiti", "Smoke Detector",
    ),
    "Health & environment": (
        "Animal Issue", "Pest Issue", "Mosquito Issue", "Odor", "Open Burn", "Dust", "Smoke Pollution",
        "Asbestos", "Noise Concern", "Lead Concern", "Smoking Ordinance Violation", "Tobacco Ordinance",
        "Drainage and Sewer", "Utilities",
    ),
    "Parks & trees": (
        "Trees", "Maintenance", "Parks and Recreation Maintenance", "Louisville Loop Issue",
        "Riverwalk Issue",
    ),
    "Social services": ("Homeless Camp Concern",),
    "Info call (NSR)": (
        "NSR Metro Agencies", "NSR Social Services", "NSR Miscellaneous", "NSR Government",
        "NSR Utility", "NSR Severe Weather", "NSR Events",
    ),
    "Other": (),
}

GROUP_NAMES: tuple[str, ...] = tuple(GROUPS)
_BY_SERVICE = {svc: g for g, svcs in GROUPS.items() for svc in svcs}


def group_of(service_name: str | None) -> str:
    return _BY_SERVICE.get(service_name or "", "Other")


def is_info_only(service_name: str | None) -> bool:
    return (service_name or "").startswith("NSR ")
