"""Official NCBI E-utilities (PubMed) client with evidence-level prioritization."""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

import httpx

from pharma_agent.clients.cache import MedicalAPICache
from pharma_agent.clients.dailymed import MedicalAPIError
from pharma_agent.security import enforce_allowed_httpx_request, validate_medical_url

NCBI_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


@dataclass
class PubMedArticle:
    """Parsed PubMed article citation and abstract."""

    pmid: str
    title: str
    journal: str
    pub_date: str
    publication_types: list[str] = field(default_factory=list)
    authors: list[str] = field(default_factory=list)
    doi: str = ""
    mesh_terms: list[str] = field(default_factory=list)
    abstract: str = ""

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


def score_publication_types(pub_types: list[str]) -> tuple[int, str]:
    """Assign evidence hierarchy score prioritizing systematic reviews & meta-analyses without excluding older landmark studies."""
    joined = " | ".join(pub_types).lower()
    if "meta-analysis" in joined or "systematic review" in joined:
        return 90, "Systematic Review / Meta-Analysis"
    if "practice guideline" in joined or "guideline" in joined:
        return 85, "Practice Guideline"
    if "randomized controlled trial" in joined:
        return 80, "Randomized Controlled Trial"
    if "clinical trial" in joined or "clinical study" in joined:
        return 70, "Clinical Study / Trial"
    if "observational" in joined or "comparative study" in joined or "multicenter" in joined:
        return 62, "Observational / Comparative Study"
    if "review" in joined:
        return 55, "Review"
    if "case reports" in joined:
        return 35, "Case Report"
    return 45, "Journal Article"


def _clean(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    raw = "".join(elem.itertext())
    return re.sub(r"\s+", " ", raw).strip()


def parse_pubmed_efetch_xml(xml_text: str) -> list[PubMedArticle]:
    """Parse PubMed EFetch XML response into PubMedArticle records."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise MedicalAPIError("PubMed", f"Malformed PubMed XML: {exc}", retryable=False) from exc

    articles: list[PubMedArticle] = []
    for art in root.findall(".//PubmedArticle"):
        pmid = _clean(art.find(".//MedlineCitation/PMID"))
        if not pmid:
            continue
        title = _clean(art.find(".//Article/ArticleTitle"))
        journal = _clean(art.find(".//Article/Journal/ISOAbbreviation")) or _clean(
            art.find(".//Article/Journal/Title")
        )
        year = _clean(art.find(".//Article/Journal/JournalIssue/PubDate/Year"))
        medline_date = _clean(art.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate"))
        pub_date = year or medline_date

        pub_types = [
            _clean(pt)
            for pt in art.findall(".//Article/PublicationTypeList/PublicationType")
            if _clean(pt)
        ]

        authors: list[str] = []
        for au in art.findall(".//Article/AuthorList/Author")[:5]:
            last = _clean(au.find("LastName"))
            ini = _clean(au.find("Initials"))
            coll = _clean(au.find("CollectiveName"))
            if last:
                authors.append(f"{last} {ini}".strip())
            elif coll:
                authors.append(coll)

        doi = ""
        for eid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if eid.attrib.get("IdType") == "doi":
                doi = _clean(eid)
                break

        mesh_terms = [
            _clean(mh.find("DescriptorName"))
            for mh in art.findall(".//MedlineCitation/MeshHeadingList/MeshHeading")[:10]
            if _clean(mh.find("DescriptorName"))
        ]

        abstract_parts: list[str] = []
        for ab in art.findall(".//Article/Abstract/AbstractText"):
            label = ab.attrib.get("Label", "").strip()
            txt = _clean(ab)
            if txt:
                abstract_parts.append(f"{label}: {txt}" if label else txt)
        abstract = "\n".join(abstract_parts)

        articles.append(
            PubMedArticle(
                pmid=pmid,
                title=title,
                journal=journal,
                pub_date=pub_date,
                publication_types=pub_types,
                authors=authors,
                doi=doi,
                mesh_terms=mesh_terms,
                abstract=abstract,
            )
        )
    return articles


class PubMedClient:
    """Client for official NCBI E-utilities with study-type ranking, rate limit, and replay cache."""

    def __init__(
        self,
        tool: str = "pharma_agent_harness",
        email: str = "researcher@example.org",
        api_key: str = "",
        timeout_sec: float = 20.0,
        transport: httpx.BaseTransport | None = None,
        simulate_unavailable: bool = False,
        enforce_rate_limit: bool = True,
        cache: MedicalAPICache | None = None,
    ) -> None:
        self._tool = tool
        self._email = email
        self._api_key = api_key
        self._simulate_unavailable = simulate_unavailable
        self._enforce_rate_limit = enforce_rate_limit
        self._cache = cache
        self._min_interval = 0.12 if api_key else 0.38
        self._last_request_ts = 0.0
        self._article_cache: dict[str, PubMedArticle] = {}
        self._client = httpx.Client(
            timeout=timeout_sec,
            follow_redirects=False,
            event_hooks={"request": [enforce_allowed_httpx_request]},
            transport=transport,
            headers={"User-Agent": f"{tool}/2.0 (mailto:{email})"},
        )

    def close(self) -> None:
        self._client.close()

    def _base_params(self) -> dict[str, str]:
        params = {"db": "pubmed", "tool": self._tool, "email": self._email}
        if self._api_key:
            params["api_key"] = self._api_key
        return params

    def _wait_rate_limit(self) -> None:
        if not self._enforce_rate_limit:
            return
        now = time.monotonic()
        elapsed = now - self._last_request_ts
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_ts = time.monotonic()

    def _get(self, endpoint: str, params: dict[str, Any]) -> str:
        if self._simulate_unavailable:
            raise MedicalAPIError(
                "PubMed",
                "NCBI E-utilities API is unavailable (simulated network/service outage).",
                retryable=True,
            )
        url = f"{NCBI_BASE_URL}/{endpoint}"
        validate_medical_url(url)

        cache_key = f"{endpoint}|{sorted(params.items())}"
        if self._cache is not None:
            cached = self._cache.get("pubmed", cache_key)
            if cached is not None:
                return str(cached["payload"])
            if self._cache.mode == "replay":
                raise MedicalAPIError(
                    "PubMed",
                    f"Replay cache miss for PubMed request: {cache_key}",
                    retryable=False,
                )

        last_err: Exception | None = None
        for attempt in range(2):
            self._wait_rate_limit()
            try:
                resp = self._client.get(url, params={**self._base_params(), **params})
            except httpx.TimeoutException as exc:
                last_err = MedicalAPIError("PubMed", f"PubMed request timed out: {exc}", retryable=True)
                continue
            except httpx.HTTPError as exc:
                raise MedicalAPIError("PubMed", f"PubMed HTTP connection error: {exc}", retryable=True) from exc

            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = MedicalAPIError(
                    "PubMed",
                    f"PubMed temporary server error HTTP {resp.status_code}",
                    retryable=True,
                )
                if attempt == 0:
                    time.sleep(0.6)
                    continue
                raise last_err
            if resp.status_code >= 400:
                raise MedicalAPIError(
                    "PubMed",
                    f"PubMed returned HTTP {resp.status_code}",
                    retryable=False,
                )
            if self._cache is not None:
                self._cache.put("pubmed", cache_key, resp.text, content_type="text")
            return resp.text
        raise last_err or MedicalAPIError("PubMed", "PubMed request failed", retryable=True)

    def search_research(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Search PubMed via esearch and enrich/prioritize results by relevance & evidence hierarchy."""
        fetch_pool = max(limit, 8)
        esearch_raw = self._get(
            "esearch.fcgi",
            {"term": query, "retmax": fetch_pool, "retmode": "json", "sort": "relevance"},
        )
        esearch_data = json.loads(esearch_raw).get("esearchresult", {})
        pmids: list[str] = [str(p) for p in esearch_data.get("idlist", []) if str(p).isdigit()]
        total_count = int(esearch_data.get("count", 0) or 0)

        if not pmids:
            return {"query": query, "total_count": total_count, "results": []}

        esummary_raw = self._get(
            "esummary.fcgi",
            {"id": ",".join(pmids), "retmode": "json"},
        )
        summary_result = json.loads(esummary_raw).get("result", {})

        results: list[dict[str, Any]] = []
        for rank_idx, pmid in enumerate(pmids):
            doc = summary_result.get(pmid, {})
            authors = [a.get("name", "") for a in (doc.get("authors") or [])[:3] if a.get("name")]
            pub_types = doc.get("pubtype", []) or []
            ev_score, ev_label = score_publication_types(pub_types)
            pub_date = str(doc.get("pubdate", ""))
            year_match = re.search(r"\b(19|20)\d{2}\b", pub_date)
            year_num = int(year_match.group(0)) if year_match else 0
            recency_bonus = 4 if year_num >= 2020 else (2 if year_num >= 2010 else 0)
            relevance_bonus = max(0, (fetch_pool - rank_idx) * 3)

            results.append(
                {
                    "pmid": pmid,
                    "title": str(doc.get("title", "")),
                    "journal": str(doc.get("source", "")),
                    "pub_date": pub_date,
                    "pub_types": pub_types,
                    "evidence_level": ev_label,
                    "authors": authors,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "_rank_score": ev_score + relevance_bonus + recency_bonus,
                }
            )

        results.sort(key=lambda r: -r["_rank_score"])
        trimmed = results[:limit]
        for r in trimmed:
            r.pop("_rank_score", None)
        return {"query": query, "total_count": total_count, "results": trimmed}

    def get_research(self, pmid: str) -> PubMedArticle:
        """Fetch full PubMed abstract and metadata via efetch XML."""
        pid = pmid.strip()
        if pid in self._article_cache:
            return self._article_cache[pid]

        xml_text = self._get("efetch.fcgi", {"id": pid, "rettype": "xml", "retmode": "xml"})
        articles = parse_pubmed_efetch_xml(xml_text)
        if not articles:
            raise MedicalAPIError(
                "PubMed",
                f"No PubMed article found for PMID {pid}",
                retryable=False,
            )
        article = articles[0]
        self._article_cache[pid] = article
        return article
