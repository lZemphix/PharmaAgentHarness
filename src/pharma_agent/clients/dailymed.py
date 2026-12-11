"""Official DailyMed RESTful API v2 client and HL7 SPL XML parser."""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

import httpx

from pharma_agent.clients.cache import MedicalAPICache
from pharma_agent.security import enforce_allowed_httpx_request, validate_medical_url

DAILYMED_BASE_URL = "https://dailymed.nlm.nih.gov/dailymed/services/v2"

LOINC_SECTION_MAP: dict[str, str] = {
    "34066-1": "boxed_warning",
    "34070-3": "contraindications",
    "43685-7": "warnings_and_precautions",
    "34071-1": "warnings",
    "42232-9": "precautions",
    "34073-7": "drug_interactions",
    "34084-4": "adverse_reactions",
    "34068-7": "dosage_and_administration",
    "43678-2": "dosage_forms_and_strengths",
    "43684-0": "use_in_specific_populations",
    "42228-7": "pregnancy",
    "77290-5": "lactation",
    "34081-0": "pediatric_use",
    "34082-8": "geriatric_use",
    "34090-1": "clinical_pharmacology",
    "34067-9": "indications_and_usage",
    "34088-5": "overdosage",
    "34089-3": "description",
    "34076-0": "patient_counseling_information",
}


class MedicalAPIError(RuntimeError):
    """Raised when an official medical API fails or is unreachable."""

    def __init__(self, source: str, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.source = source
        self.retryable = retryable


@dataclass
class ParsedSPLSection:
    """Single parsed section from an HL7 SPL drug label."""

    key: str
    loinc_code: str
    title: str
    text: str


@dataclass
class ParsedSPLLabel:
    """Structured representation of a DailyMed HL7 SPL label."""

    setid: str
    title: str
    effective_date: str
    product_names: list[str] = field(default_factory=list)
    generic_names: list[str] = field(default_factory=list)
    active_ingredients: list[str] = field(default_factory=list)
    sections: list[ParsedSPLSection] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={self.setid}"


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _clean_text(node: ET.Element | None) -> str:
    if node is None:
        return ""
    raw = " ".join(part.strip() for part in node.itertext() if part and part.strip())
    return re.sub(r"\s+", " ", raw).strip()


def _extract_section_text(section_el: ET.Element) -> str:
    """Extract readable text from a section's <text> block and direct child subsections."""
    parts: list[str] = []
    for child in section_el:
        tag = _local_tag(child.tag)
        if tag == "text":
            txt = _clean_text(child)
            if txt:
                parts.append(txt)
        elif tag == "component":
            sub = child.find("{urn:hl7-org:v3}section")
            if sub is None:
                sub = child.find("section")
            if sub is not None:
                sub_title = ""
                for sc in sub:
                    if _local_tag(sc.tag) == "title":
                        sub_title = _clean_text(sc)
                        break
                sub_text = _extract_section_text(sub)
                if sub_title and sub_text:
                    parts.append(f"{sub_title}: {sub_text}")
                elif sub_text:
                    parts.append(sub_text)
    return "\n".join(parts).strip()


def parse_spl_xml(xml_text: str, setid: str) -> ParsedSPLLabel:
    """Parse HL7 v3 SPL XML returned by DailyMed /v2/spls/{setid}.xml."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise MedicalAPIError("DailyMed", f"Malformed SPL XML for {setid}: {exc}", retryable=False) from exc

    doc_title = ""
    effective_date = ""
    for child in root:
        tag = _local_tag(child.tag)
        if tag == "title" and not doc_title:
            doc_title = _clean_text(child)
        elif tag == "effectiveTime" and not effective_date:
            effective_date = child.attrib.get("value", "")

    product_names: list[str] = []
    generic_names: list[str] = []
    active_ingredients: list[str] = []
    seen_prod: set[str] = set()
    seen_gen: set[str] = set()
    seen_ing: set[str] = set()

    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag == "manufacturedProduct":
            for ch in elem:
                ctag = _local_tag(ch.tag)
                if ctag == "name":
                    val = _clean_text(ch)
                    if val and val.lower() not in seen_prod:
                        seen_prod.add(val.lower())
                        product_names.append(val)
                elif ctag == "asEntityWithGeneric":
                    for sub in ch.iter():
                        if _local_tag(sub.tag) == "name":
                            gval = _clean_text(sub)
                            if gval and gval.lower() not in seen_gen:
                                seen_gen.add(gval.lower())
                                generic_names.append(gval)
        elif tag == "ingredient":
            cls = elem.attrib.get("classCode", "")
            if cls.startswith("ACTI"):
                sub_name = ""
                moi_name = ""
                strength_num = ""
                strength_den = ""
                for sub in elem.iter():
                    stag = _local_tag(sub.tag)
                    if stag == "ingredientSubstance":
                        for n in sub:
                            if _local_tag(n.tag) == "name" and not sub_name:
                                sub_name = _clean_text(n)
                    elif stag == "activeMoiety":
                        for n in sub.iter():
                            if _local_tag(n.tag) == "name" and not moi_name:
                                moi_name = _clean_text(n)
                    elif stag == "numerator":
                        val = sub.attrib.get("value", "")
                        unit = sub.attrib.get("unit", "")
                        if val:
                            strength_num = f"{val} {unit}".strip()
                    elif stag == "denominator":
                        val = sub.attrib.get("value", "")
                        unit = sub.attrib.get("unit", "")
                        if val and val != "1":
                            strength_den = f"{val} {unit}".strip()
                label = sub_name or moi_name
                if label:
                    if moi_name and moi_name.lower() != label.lower():
                        label = f"{label} (active moiety: {moi_name})"
                    if strength_num:
                        strength = f"{strength_num}/{strength_den}" if strength_den else strength_num
                        label = f"{label} [{strength}]"
                    if label.lower() not in seen_ing:
                        seen_ing.add(label.lower())
                        active_ingredients.append(label)

    sections: list[ParsedSPLSection] = []
    seen_sections: set[tuple[str, str]] = set()
    for sec in root.iter():
        if _local_tag(sec.tag) != "section":
            continue
        code_val = ""
        display_name = ""
        sec_title = ""
        for ch in sec:
            ctag = _local_tag(ch.tag)
            if ctag == "code":
                code_val = ch.attrib.get("code", "")
                display_name = ch.attrib.get("displayName", "")
            elif ctag == "title":
                sec_title = _clean_text(ch)

        if code_val == "48780-1":
            continue

        norm_key = LOINC_SECTION_MAP.get(code_val, "")
        if not norm_key and sec_title:
            slug = re.sub(r"[^a-z0-9]+", "_", sec_title.lower()).strip("_")
            norm_key = slug[:60] if slug else "section"
        elif not norm_key and display_name:
            norm_key = re.sub(r"[^a-z0-9]+", "_", display_name.lower()).strip("_")[:60]

        if not norm_key:
            continue

        text = _extract_section_text(sec)
        if not text:
            continue
        dedup_key = (norm_key, sec_title.lower())
        if dedup_key in seen_sections:
            continue
        seen_sections.add(dedup_key)
        sections.append(
            ParsedSPLSection(
                key=norm_key,
                loinc_code=code_val,
                title=sec_title or display_name or norm_key,
                text=text,
            )
        )

    title_final = (
        (product_names[0] if product_names else "")
        or (generic_names[0] if generic_names else "")
        or doc_title[:140]
        or setid
    )
    return ParsedSPLLabel(
        setid=setid.lower(),
        title=title_final,
        effective_date=effective_date,
        product_names=product_names,
        generic_names=generic_names,
        active_ingredients=active_ingredients,
        sections=sections,
    )


class DailyMedClient:
    """Client for official DailyMed RESTful API v2 with rate limit, retry, and replay cache."""

    def __init__(
        self,
        timeout_sec: float = 20.0,
        transport: httpx.BaseTransport | None = None,
        simulate_unavailable: bool = False,
        cache: MedicalAPICache | None = None,
        enforce_rate_limit: bool = True,
    ) -> None:
        self._simulate_unavailable = simulate_unavailable
        self._cache = cache
        self._enforce_rate_limit = enforce_rate_limit
        self._min_interval = 0.25
        self._last_request_ts = 0.0
        self._label_cache: dict[str, ParsedSPLLabel] = {}
        self._client = httpx.Client(
            timeout=timeout_sec,
            follow_redirects=False,
            event_hooks={"request": [enforce_allowed_httpx_request]},
            transport=transport,
            headers={"User-Agent": "PharmaAgentResearchHarness/2.0 (Python httpx)"},
        )

    def close(self) -> None:
        self._client.close()

    def _wait_rate_limit(self) -> None:
        if not self._enforce_rate_limit:
            return
        now = time.monotonic()
        elapsed = now - self._last_request_ts
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_ts = time.monotonic()

    def _get(self, url: str, params: dict[str, Any] | None = None) -> str:
        if self._simulate_unavailable:
            raise MedicalAPIError(
                "DailyMed",
                "DailyMed API is unavailable (simulated network/service outage).",
                retryable=True,
            )
        validate_medical_url(url)

        cache_key = f"{url}|{sorted((params or {}).items())}"
        if self._cache is not None:
            cached = self._cache.get("dailymed", cache_key)
            if cached is not None:
                return str(cached["payload"])
            if self._cache.mode == "replay":
                raise MedicalAPIError(
                    "DailyMed",
                    f"Replay cache miss for DailyMed request: {cache_key}",
                    retryable=False,
                )

        last_err: Exception | None = None
        for attempt in range(2):
            self._wait_rate_limit()
            try:
                resp = self._client.get(url, params=params)
            except httpx.TimeoutException as exc:
                last_err = MedicalAPIError("DailyMed", f"DailyMed request timed out: {exc}", retryable=True)
                continue
            except httpx.HTTPError as exc:
                raise MedicalAPIError("DailyMed", f"DailyMed HTTP connection error: {exc}", retryable=True) from exc

            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = MedicalAPIError(
                    "DailyMed",
                    f"DailyMed temporary server error HTTP {resp.status_code}",
                    retryable=True,
                )
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                raise last_err
            if resp.status_code == 404:
                raise MedicalAPIError(
                    "DailyMed",
                    f"DailyMed record not found (HTTP 404) for {url}",
                    retryable=False,
                )
            if resp.status_code >= 400:
                raise MedicalAPIError(
                    "DailyMed",
                    f"DailyMed returned HTTP {resp.status_code}",
                    retryable=False,
                )
            if self._cache is not None:
                self._cache.put("dailymed", cache_key, resp.text, content_type="text")
            return resp.text

        raise last_err or MedicalAPIError("DailyMed", "DailyMed request failed", retryable=True)

    def search_drug(self, drug_name: str, limit: int = 5) -> dict[str, Any]:
        """Search DailyMed SPL labels by generic or brand drug name."""
        import json as _json

        raw_text = self._get(
            f"{DAILYMED_BASE_URL}/spls.json",
            params={"drug_name": drug_name, "pagesize": limit},
        )
        payload = _json.loads(raw_text)
        raw_items = payload.get("data", []) or []
        results = [
            {
                "setid": str(item.get("setid", "")).lower(),
                "title": str(item.get("title", "")),
                "published_date": str(item.get("published_date", "")),
                "spl_version": item.get("spl_version"),
                "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={str(item.get('setid', '')).lower()}",
            }
            for item in raw_items
            if item.get("setid")
        ]

        suggestions: list[str] = []
        if not results:
            try:
                dn_raw = self._get(
                    f"{DAILYMED_BASE_URL}/drugnames.json",
                    params={"drug_name": drug_name, "pagesize": 5},
                )
                dn_data = _json.loads(dn_raw).get("data", []) or []
                suggestions = [str(d.get("drug_name", "")) for d in dn_data if d.get("drug_name")]
            except MedicalAPIError:
                suggestions = []

        return {
            "query": drug_name,
            "count": len(results),
            "results": results,
            "name_suggestions": suggestions,
        }

    def get_drug_label(self, setid: str) -> ParsedSPLLabel:
        """Fetch and parse full SPL XML document for a DailyMed SETID."""
        sid = setid.strip().lower()
        if sid in self._label_cache:
            return self._label_cache[sid]
        xml_text = self._get(f"{DAILYMED_BASE_URL}/spls/{sid}.xml")
        parsed = parse_spl_xml(xml_text, sid)
        self._label_cache[sid] = parsed
        return parsed

    def find_label_section(self, setid: str, section_query: str) -> tuple[ParsedSPLLabel, ParsedSPLSection | None]:
        """Find a matching section inside a DailyMed SPL label."""
        label = self.get_drug_label(setid)
        q = section_query.strip().lower()
        q_norm = re.sub(r"[^a-z0-9]+", "_", q).strip("_")

        for sec in label.sections:
            if sec.loinc_code.lower() == q or sec.key.lower() == q_norm:
                return label, sec

        aliases: dict[str, tuple[str, ...]] = {
            "boxed_warning": ("boxed", "black_box"),
            "contraindications": ("contraindication",),
            "warnings_and_precautions": ("warning", "precaution", "hypersensitivity", "allergy", "anaphylaxis"),
            "drug_interactions": ("interaction", "cyp", "concomitant"),
            "adverse_reactions": ("adverse", "side_effect"),
            "dosage_and_administration": ("dosage", "administration", "dose", "renal_impairment"),
            "use_in_specific_populations": ("population", "pregnancy", "lactation", "geriatric", "pediatric", "renal", "hepatic"),
            "clinical_pharmacology": ("pharmacology", "pharmacokinetic", "pharmacodynamic", "mechanism"),
        }
        for canonical, keywords in aliases.items():
            if any(kw in q_norm for kw in keywords):
                for sec in label.sections:
                    if sec.key == canonical:
                        return label, sec

        for sec in label.sections:
            if q in sec.title.lower() or q_norm in sec.key.lower():
                return label, sec

        return label, None
