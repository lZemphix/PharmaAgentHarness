"""Tests for DailyMed/PubMed clients, XML parsers, PubMed study ranking, and replay cache."""

from __future__ import annotations

from pathlib import Path
import httpx
import pytest

from pharma_agent.clients.cache import MedicalAPICache
from pharma_agent.clients.dailymed import DailyMedClient, MedicalAPIError, parse_spl_xml
from pharma_agent.clients.pubmed import PubMedClient, parse_pubmed_efetch_xml
from pharma_agent.tools import truncate_with_notice

SAMPLE_SPL_XML = """<?xml version="1.0" encoding="UTF-8"?>
<document xmlns="urn:hl7-org:v3">
  <title>WARFARIN SODIUM TABLETS</title>
  <effectiveTime value="20261109"/>
  <setId root="73b8e5ab-86f8-44f8-b290-346acb81c9ae"/>
  <component>
    <structuredBody>
      <component>
        <section>
          <code code="48780-1" codeSystem="2.16.840.1.113883.6.1" displayName="SPL product data elements section"/>
          <subject>
            <manufacturedProduct>
              <manufacturedProduct>
                <name>Warfarin Sodium</name>
                <asEntityWithGeneric>
                  <genericMedicine><name>Warfarin Sodium</name></genericMedicine>
                </asEntityWithGeneric>
                <ingredient classCode="ACTIB">
                  <quantity><numerator value="5" unit="mg"/><denominator value="1" unit="1"/></quantity>
                  <ingredientSubstance>
                    <name>WARFARIN SODIUM</name>
                    <activeMoiety><activeMoiety><name>WARFARIN</name></activeMoiety></activeMoiety>
                  </ingredientSubstance>
                </ingredient>
              </manufacturedProduct>
            </manufacturedProduct>
          </subject>
        </section>
      </component>
      <component>
        <section>
          <code code="34066-1" codeSystem="2.16.840.1.113883.6.1" displayName="BOXED WARNING SECTION"/>
          <title>WARNING: BLEEDING RISK</title>
          <text><paragraph>Warfarin sodium can cause major or fatal bleeding.</paragraph></text>
        </section>
      </component>
      <component>
        <section>
          <code code="34073-7" codeSystem="2.16.840.1.113883.6.1" displayName="DRUG INTERACTIONS SECTION"/>
          <title>7 DRUG INTERACTIONS</title>
          <text><paragraph>NSAIDs such as ibuprofen increase risk of serious gastrointestinal bleeding. Monitor INR closely.</paragraph></text>
        </section>
      </component>
    </structuredBody>
  </component>
</document>
"""

SAMPLE_ASPIRIN_SPL_XML = """<?xml version="1.0" encoding="UTF-8"?>
<document xmlns="urn:hl7-org:v3">
  <title>ASPIRIN TABLETS</title>
  <effectiveTime value="20261001"/>
  <setId root="11111111-1111-4111-8111-111111111111"/>
  <component>
    <structuredBody>
      <component>
        <section>
          <code code="34073-7" codeSystem="2.16.840.1.113883.6.1" displayName="DRUG INTERACTIONS SECTION"/>
          <title>7 DRUG INTERACTIONS</title>
          <text><paragraph>Ibuprofen may interfere with the antiplatelet effect of low-dose aspirin.</paragraph></text>
        </section>
      </component>
    </structuredBody>
  </component>
</document>
"""

SAMPLE_PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>42194417</PMID>
      <Article>
        <Journal>
          <ISOAbbreviation>Thromb Res</ISOAbbreviation>
          <JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>Risk of bleeding with concomitant warfarin and ibuprofen therapy.</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">NSAIDs affect platelet function.</AbstractText>
          <AbstractText Label="CONCLUSIONS">Concurrent ibuprofen increases bleeding risk with warfarin.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author><LastName>Smith</LastName><Initials>JA</Initials></Author>
        </AuthorList>
        <PublicationTypeList>
          <PublicationType>Systematic Review</PublicationType>
        </PublicationTypeList>
      </Article>
      <MeshHeadingList>
        <MeshHeading><DescriptorName>Warfarin</DescriptorName></MeshHeading>
      </MeshHeadingList>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="doi">10.1016/j.thromres.2025.001</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_parse_spl_xml_extracts_ingredients_and_sections():
    label = parse_spl_xml(SAMPLE_SPL_XML, "73b8e5ab-86f8-44f8-b290-346acb81c9ae")
    assert label.title == "Warfarin Sodium"
    assert any("WARFARIN SODIUM" in ing for ing in label.active_ingredients)
    keys = {s.key for s in label.sections}
    assert "boxed_warning" in keys
    assert "drug_interactions" in keys


def test_dailymed_client_mock_transport_and_record_replay(tmp_path: Path):
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if request.url.path.endswith("/spls.json"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "setid": "73b8e5ab-86f8-44f8-b290-346acb81c9ae",
                            "title": "WARFARIN SODIUM TABLET",
                            "published_date": "Nov 12, 2026",
                            "spl_version": 3,
                        }
                    ]
                },
            )
        if request.url.path.endswith("/73b8e5ab-86f8-44f8-b290-346acb81c9ae.xml"):
            return httpx.Response(200, text=SAMPLE_SPL_XML)
        return httpx.Response(404)

    record_cache = MedicalAPICache(cache_dir=tmp_path, mode="record")
    dm_rec = DailyMedClient(transport=httpx.MockTransport(handler), cache=record_cache, enforce_rate_limit=False)
    res = dm_rec.search_drug("warfarin")
    assert res["count"] == 1
    dm_rec.close()
    assert calls["count"] == 1

    # Replay mode must work with failing network transport
    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Replay mode must not perform network calls!")

    replay_cache = MedicalAPICache(cache_dir=tmp_path, mode="replay")
    dm_rep = DailyMedClient(transport=httpx.MockTransport(fail_handler), cache=replay_cache, enforce_rate_limit=False)
    res2 = dm_rep.search_drug("warfarin")
    assert res2["results"][0]["setid"] == "73b8e5ab-86f8-44f8-b290-346acb81c9ae"
    dm_rep.close()


def test_pubmed_prioritizes_systematic_reviews_over_case_reports():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"count": "2", "idlist": ["11111111", "42194417"]}})
        if request.url.path.endswith("esummary.fcgi"):
            return httpx.Response(
                200,
                json={
                    "result": {
                        "11111111": {
                            "title": "Case report of bleeding",
                            "source": "Case Rep",
                            "pubdate": "2024",
                            "pubtype": ["Case Reports"],
                            "authors": [{"name": "Doe J"}],
                        },
                        "42194417": {
                            "title": "Systematic review of warfarin ibuprofen",
                            "source": "Thromb Res",
                            "pubdate": "2025",
                            "pubtype": ["Systematic Review", "Meta-Analysis"],
                            "authors": [{"name": "Smith JA"}],
                        },
                    }
                },
            )
        if request.url.path.endswith("efetch.fcgi"):
            return httpx.Response(200, text=SAMPLE_PUBMED_XML)
        return httpx.Response(404)

    pm = PubMedClient(transport=httpx.MockTransport(handler), enforce_rate_limit=False)
    sr = pm.search_research("warfarin ibuprofen")
    assert sr["results"][0]["pmid"] == "42194417"
    assert "Systematic Review" in sr["results"][0]["evidence_level"]
    pm.close()

    parsed = parse_pubmed_efetch_xml(SAMPLE_PUBMED_XML)
    assert len(parsed) == 1


def test_dailymed_simulated_unavailable():
    dm = DailyMedClient(simulate_unavailable=True)
    with pytest.raises(MedicalAPIError) as exc_info:
        dm.search_drug("warfarin")
    assert exc_info.value.retryable is True
    dm.close()


def test_truncate_with_notice_explicitly_warns():
    long_text = "A" * 1500
    out, was_truncated = truncate_with_notice(long_text, 600, "DailyMed test")
    assert was_truncated is True
    assert len(out) <= 600
    assert "[TRUNCATED:" in out
