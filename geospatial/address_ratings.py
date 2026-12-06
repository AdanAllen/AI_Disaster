"""Address hazard bands from explicit, reviewed map categories."""


def fema_flood_band(features: list[dict], panel: dict) -> dict[str, str] | None:
    """Translate a supported FEMA category on a single effective printed panel."""
    if not features or not panel:
        return None
    categories = set()
    for feature in features:
        zone = str(feature.get("zone") or "").strip().upper()
        subtype = str(feature.get("zone_subtype") or "").strip().upper()
        sfha = str(feature.get("sfha") or "").strip().upper()
        if sfha == "T" and zone.startswith(("A", "V")):
            categories.add(("High", f"FEMA Zone {zone} · Special Flood Hazard Area"))
        elif zone == "X" and sfha == "F" and subtype == "0.2 PCT ANNUAL CHANCE FLOOD HAZARD":
            categories.add(("Medium", "FEMA Zone X (shaded) · 0.2% annual-chance flood area"))
        elif zone == "X" and sfha == "F" and subtype == "AREA OF MINIMAL FLOOD HAZARD":
            categories.add(("Low", "FEMA Zone X (unshaded) · Area of Minimal Flood Hazard"))
        else:
            return None
    if len(categories) != 1:
        return None
    level, category = categories.pop()
    return {
        "level": level,
        "label": f"{level} mapped flood hazard",
        "category": category,
        "reference": f"FEMA panel {panel['FIRM_PAN']} · effective {panel['EFF_DATE']}",
        "limitation": "Street flooding, drainage, and building elevation can change how water affects you. Check the official map for parcel and insurance questions.",
    }


def calfire_sra_band(features: list[dict], edition: str) -> dict[str, str] | None:
    """Preserve the exact severity on a reviewed, effective SRA map."""
    return wildfire_severity_band(features, edition, "CAL FIRE Fire Hazard Severity Zone")


def wildfire_severity_band(features: list[dict], edition: str, designation: str) -> dict[str, str] | None:
    """Preserve the issuing agency's designation alongside the mapped band."""
    categories = {str(feature.get("hazard_class") or "").strip().title() for feature in features}
    if len(categories) != 1 or not edition:
        return None
    category = categories.pop()
    level = {"Moderate": "Medium", "High": "High", "Very High": "High"}.get(category)
    if not level:
        return None
    return {
        "level": level,
        "label": f"{level} mapped wildfire hazard",
        "category": f"{designation} · {category}",
        "reference": edition,
        "limitation": "The zone describes fire behavior and long-term hazard. Smoke, evacuation, and the building’s resistance to embers require separate checks.",
    }
