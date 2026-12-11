"""ContextManager for token budgeting, server tokenizer integration, and controlled compaction."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import httpx

from pharma_agent.config import AppConfig
from pharma_agent.evidence_store import EvidenceSnippet


@dataclass
class ContextSnapshot:
    """Measured or conservatively estimated token usage before an LLM call."""

    tokens_used: int
    context_limit: int
    available_input_budget: int
    soft_limit: int
    utilization_ratio: float
    exceeds_soft_limit: bool
    exceeds_hard_limit: bool


@dataclass
class SynthesisContextResult:
    """Result of packing curated evidence into a fresh Stage 3 synthesis context."""

    evidence_text: str
    included_evidence_ids: list[str] = field(default_factory=list)
    omitted_evidence_ids: list[str] = field(default_factory=list)
    context_limited: bool = False
    snapshot: ContextSnapshot | None = None


class ContextManager:
    """Manages LLM context budget using llama-server /tokenize with conservative fallback."""

    def __init__(
        self,
        config: AppConfig,
        tokenizer_transport: httpx.BaseTransport | None = None,
        enable_server_tokenize: bool = True,
    ) -> None:
        self._config = config
        self._context_size = config.llm_context_size
        self._reserved_output = config.context_reserved_output_tokens
        self._safety_margin = config.context_safety_margin_tokens
        self._soft_ratio = config.context_soft_limit_ratio
        self._enable_server_tokenize = enable_server_tokenize
        self._tokenize_url = self._derive_tokenize_url(config.llm_base_url)
        self._server_tokenize_failed = False
        self._token_cache: dict[str, int] = {}
        self._client = (
            httpx.Client(timeout=2.0, transport=tokenizer_transport)
            if enable_server_tokenize and self._tokenize_url
            else None
        )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    @staticmethod
    def _derive_tokenize_url(base_url: str) -> str:
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return f"{base}/tokenize" if base else ""

    @property
    def available_input_budget(self) -> int:
        return max(512, self._context_size - self._reserved_output - self._safety_margin)

    @property
    def soft_limit(self) -> int:
        return max(384, int(self.available_input_budget * self._soft_ratio))

    def count_text_tokens(self, text: str) -> int:
        """Count tokens via llama-server /tokenize if available, else conservative estimate."""
        if not text:
            return 0
        cached = self._token_cache.get(text)
        if cached is not None:
            return cached

        if self._client is not None and not self._server_tokenize_failed:
            try:
                resp = self._client.post(self._tokenize_url, json={"content": text})
                if resp.status_code == 200:
                    data = resp.json()
                    tokens = data.get("tokens")
                    if isinstance(tokens, list):
                        count = len(tokens)
                        self._token_cache[text] = count
                        return count
            except Exception:
                # Avoid repeatedly timing out if server has no /tokenize or is mocked
                self._server_tokenize_failed = True

        # Conservative fallback: accounts for English + denser Cyrillic tokenization
        cyrillic_chars = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
        other_chars = len(text) - cyrillic_chars
        est = math.ceil(other_chars / 3.2 + cyrillic_chars / 1.8) + 2
        self._token_cache[text] = est
        return est

    def count_messages_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        total = 12  # chat template priming overhead
        if tools:
            total += self.count_text_tokens(json.dumps(tools, ensure_ascii=False)) + 24
        for msg in messages:
            total += 8  # role + message wrapper overhead
            content = msg.get("content") or ""
            if isinstance(content, str):
                total += self.count_text_tokens(content)
            else:
                total += self.count_text_tokens(json.dumps(content, ensure_ascii=False))
            if msg.get("tool_calls"):
                total += self.count_text_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False)) + 8
        return total

    def measure_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ContextSnapshot:
        used = self.count_messages_tokens(messages, tools)
        budget = self.available_input_budget
        soft = self.soft_limit
        ratio = used / max(1, self._context_size)
        return ContextSnapshot(
            tokens_used=used,
            context_limit=self._context_size,
            available_input_budget=budget,
            soft_limit=soft,
            utilization_ratio=ratio,
            exceeds_soft_limit=used > soft,
            exceeds_hard_limit=used > budget,
        )

    def compact_evidence_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], ContextSnapshot, bool]:
        """Shrink older Stage 2 tool payloads when approaching soft/hard budget without losing patient input.

        Full medical texts remain safely stored in EvidenceStore outside the model context.
        """
        snap = self.measure_request(messages, tools)
        if not snap.exceeds_soft_limit:
            return messages, snap, False

        compacted = [dict(m) for m in messages]
        # Keep index 0 (system), index 1 (initial user/plan), and the latest 2 messages intact
        protected_tail = max(2, len(compacted) - 2)
        for idx in range(2, protected_tail):
            msg = compacted[idx]
            if msg.get("role") == "tool":
                content = str(msg.get("content") or "")
                if len(content) > 420 and "[COMPACTED_IN_CONTEXT" not in content:
                    first_lines = "\n".join(content.splitlines()[:4])[:280]
                    msg["content"] = (
                        f"{first_lines}\n"
                        "[COMPACTED_IN_CONTEXT: Older full tool output compacted to stay within context budget. "
                        "Original text remains preserved in EvidenceStore for synthesis.]"
                    )
            snap = self.measure_request(compacted, tools)
            if not snap.exceeds_soft_limit:
                return compacted, snap, True

        # If still over hard limit, compact older assistant+tool pairs cleanly while keeping system + user
        if snap.exceeds_hard_limit and len(compacted) > 6:
            trimmed = compacted[:2] + compacted[-4:]
            snap_trimmed = self.measure_request(trimmed, tools)
            return trimmed, snap_trimmed, True

        return compacted, snap, True

    def build_synthesis_evidence_block(
        self,
        system_prompt: str,
        base_user_prompt: str,
        snippets: list[EvidenceSnippet],
    ) -> SynthesisContextResult:
        """Select and format as many prioritized EvidenceSnippets as fit within available_input_budget.

        Never silently truncates a snippet's quote; either includes the snippet intact or omits it explicitly.
        """
        base_tokens = self.count_messages_tokens(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": base_user_prompt},
            ]
        )
        budget = self.available_input_budget
        remaining = budget - base_tokens - 120  # reserve framing overhead

        included_blocks: list[str] = []
        included_ids: list[str] = []
        omitted_ids: list[str] = []

        for snip in snippets:
            block = (
                f"[{snip.evidence_id}] Source={snip.source_type} | ID={snip.source_id} | "
                f"Title={snip.document_title} | Section={snip.section_name} | "
                f"Date={snip.published_or_updated_at or 'N/A'} | URL={snip.url}\n"
                f"Text:\n{snip.original_text}\n"
            )
            block_tokens = self.count_text_tokens(block) + 4
            if block_tokens <= remaining:
                included_blocks.append(block)
                included_ids.append(snip.evidence_id)
                remaining -= block_tokens
            else:
                omitted_ids.append(f"{snip.evidence_id} ({snip.source_id}:{snip.section_name})")

        evidence_text = "\n---\n".join(included_blocks) if included_blocks else "(Подтверждённые фрагменты документов отсутствуют.)"
        final_user = base_user_prompt.replace("{{EVIDENCE_PLACEHOLDER}}", evidence_text)
        snap = self.measure_request(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": final_user},
            ]
        )
        context_limited = bool(omitted_ids) or snap.exceeds_hard_limit
        return SynthesisContextResult(
            evidence_text=evidence_text,
            included_evidence_ids=included_ids,
            omitted_evidence_ids=omitted_ids,
            context_limited=context_limited,
            snapshot=snap,
        )
