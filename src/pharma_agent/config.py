"""Configuration management for pharma_agent v2.1."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ReasoningMode = Literal["auto", "on", "off"]
MedicalAPIMode = Literal["live", "replay", "record"]


def load_dotenv_file(dotenv_path: Path | None = None) -> None:
    """Load key=value pairs from .env without overriding existing environment vars."""
    path = dotenv_path or Path(".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _parse_bool(val: str, default: bool) -> bool:
    v = val.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return default


def _parse_reasoning(val: str) -> ReasoningMode:
    v = val.strip().lower()
    if v in ("auto", "on", "off"):
        return v  # type: ignore[return-value]
    return "auto"


class AppConfig(BaseModel):
    """Runtime settings for the v2.1 multi-stage agentic harness."""

    llm_base_url: str = Field(default="http://127.0.0.1:8080/v1")
    llm_api_key: str = Field(default="local-llama-cpp")
    llm_model: str = Field(default="")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=4096, ge=128, le=32768)
    llm_max_tokens_planning: int = Field(default=1024, ge=128, le=16384)
    llm_max_tokens_evidence: int = Field(default=1024, ge=128, le=16384)
    llm_max_tokens_synthesis: int = Field(default=4096, ge=256, le=32768)
    llm_max_tokens_critic: int = Field(default=1536, ge=128, le=16384)
    llm_timeout_sec: float = Field(default=120.0, gt=0.0)
    llm_seed: int | None = Field(default=None)
    llm_use_json_schema: bool = Field(default=False)

    # ContextManager configuration
    llm_context_size: int = Field(default=32768, ge=2048, le=262144)
    context_reserved_output_tokens: int = Field(default=4096, ge=256, le=16384)
    context_safety_margin_tokens: int = Field(default=1024, ge=128, le=8192)
    context_soft_limit_ratio: float = Field(default=0.75, gt=0.3, le=0.95)

    # Multi-stage budgets & loop limits
    agent_max_iterations: int = Field(default=8, ge=1, le=30)
    agent_max_total_sec: float = Field(default=300.0, gt=0.0)
    max_tools_per_iteration: int = Field(default=3, ge=1, le=10)
    max_total_tool_calls: int = Field(default=14, ge=1, le=50)
    max_json_repairs: int = Field(default=2, ge=0, le=5)
    max_critic_revisions: int = Field(default=1, ge=0, le=3)
    tool_http_timeout_sec: float = Field(default=20.0, gt=0.0)
    max_tool_output_chars: int = Field(default=5500, ge=500, le=30000)

    # Optional per-stage reasoning settings
    reasoning_default: ReasoningMode = Field(default="auto")
    reasoning_planning: ReasoningMode = Field(default="auto")
    reasoning_evidence: ReasoningMode = Field(default="auto")
    reasoning_synthesis: ReasoningMode = Field(default="auto")
    reasoning_critic: ReasoningMode = Field(default="auto")

    # API mode & persistent cache
    medical_api_mode: MedicalAPIMode = Field(default="live")
    medical_cache_dir: str = Field(default=".cache/medical_api")
    enable_persistent_cache: bool = Field(default=False)

    ncbi_tool: str = Field(default="pharma_agent_harness")
    ncbi_email: str = Field(default="researcher@example.org")
    ncbi_api_key: str = Field(default="")

    results_dir: str = Field(default="results")
    benchmark_output_csv: str = Field(default="results/benchmark_results.csv")

    def reasoning_for_stage(self, stage: str) -> ReasoningMode:
        mapping = {
            "planning": self.reasoning_planning,
            "evidence_collection": self.reasoning_evidence,
            "synthesis": self.reasoning_synthesis,
            "critic": self.reasoning_critic,
        }
        mode = mapping.get(stage, self.reasoning_default)
        return self.reasoning_default if mode == "auto" and self.reasoning_default != "auto" else mode

    def max_tokens_for_stage(self, stage: str) -> int:
        mapping = {
            "planning": self.llm_max_tokens_planning,
            "evidence_collection": self.llm_max_tokens_evidence,
            "synthesis": self.llm_max_tokens_synthesis,
            "json_repair": self.llm_max_tokens_synthesis,
            "critic": self.llm_max_tokens_critic,
        }
        return mapping.get(stage, self.llm_max_tokens)

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> AppConfig:
        load_dotenv_file(dotenv_path)
        seed_raw = os.getenv("LLM_SEED", "").strip()
        seed_val = int(seed_raw) if seed_raw.lstrip("-").isdigit() and seed_raw else None
        api_mode_raw = os.getenv("MEDICAL_API_MODE", "live").strip().lower()
        api_mode: MedicalAPIMode = api_mode_raw if api_mode_raw in ("live", "replay", "record") else "live"  # type: ignore[assignment]
        base_max = int(os.getenv("LLM_MAX_TOKENS", "4096"))

        return cls(
            llm_base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1").strip(),
            llm_api_key=os.getenv("LLM_API_KEY", "local-llama-cpp").strip(),
            llm_model=os.getenv("LLM_MODEL", "").strip(),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            llm_max_tokens=base_max,
            llm_max_tokens_planning=int(os.getenv("LLM_MAX_TOKENS_PLANNING", "1024")),
            llm_max_tokens_evidence=int(os.getenv("LLM_MAX_TOKENS_EVIDENCE", "1024")),
            llm_max_tokens_synthesis=int(os.getenv("LLM_MAX_TOKENS_SYNTHESIS", str(base_max))),
            llm_max_tokens_critic=int(os.getenv("LLM_MAX_TOKENS_CRITIC", "1536")),
            llm_timeout_sec=float(os.getenv("LLM_TIMEOUT_SEC", "120.0")),
            llm_seed=seed_val,
            llm_use_json_schema=_parse_bool(os.getenv("LLM_USE_JSON_SCHEMA", "false"), False),
            llm_context_size=int(os.getenv("LLM_CONTEXT_SIZE", "32768")),
            context_reserved_output_tokens=int(os.getenv("CONTEXT_RESERVED_OUTPUT_TOKENS", "4096")),
            context_safety_margin_tokens=int(os.getenv("CONTEXT_SAFETY_MARGIN_TOKENS", "1024")),
            context_soft_limit_ratio=float(os.getenv("CONTEXT_SOFT_LIMIT_RATIO", "0.75")),
            agent_max_iterations=int(os.getenv("AGENT_MAX_ITERATIONS", "8")),
            agent_max_total_sec=float(os.getenv("AGENT_MAX_TOTAL_SEC", "300.0")),
            max_tools_per_iteration=int(os.getenv("MAX_TOOLS_PER_ITERATION", "3")),
            max_total_tool_calls=int(os.getenv("MAX_TOTAL_TOOL_CALLS", "14")),
            max_json_repairs=int(os.getenv("MAX_JSON_REPAIRS", "2")),
            max_critic_revisions=int(os.getenv("MAX_CRITIC_REVISIONS", "1")),
            tool_http_timeout_sec=float(os.getenv("TOOL_HTTP_TIMEOUT_SEC", "20.0")),
            max_tool_output_chars=int(os.getenv("MAX_TOOL_OUTPUT_CHARS", "5500")),
            reasoning_default=_parse_reasoning(os.getenv("REASONING_DEFAULT", "auto")),
            reasoning_planning=_parse_reasoning(os.getenv("REASONING_PLANNING", "auto")),
            reasoning_evidence=_parse_reasoning(os.getenv("REASONING_EVIDENCE", "auto")),
            reasoning_synthesis=_parse_reasoning(os.getenv("REASONING_SYNTHESIS", "auto")),
            reasoning_critic=_parse_reasoning(os.getenv("REASONING_CRITIC", "auto")),
            medical_api_mode=api_mode,
            medical_cache_dir=os.getenv("MEDICAL_CACHE_DIR", ".cache/medical_api").strip(),
            enable_persistent_cache=_parse_bool(os.getenv("ENABLE_PERSISTENT_CACHE", "false"), False),
            ncbi_tool=os.getenv("NCBI_TOOL", "pharma_agent_harness").strip(),
            ncbi_email=os.getenv("NCBI_EMAIL", "researcher@example.org").strip(),
            ncbi_api_key=os.getenv("NCBI_API_KEY", "").strip(),
            results_dir=os.getenv("RESULTS_DIR", "results").strip(),
            benchmark_output_csv=os.getenv(
                "BENCHMARK_OUTPUT_CSV", "results/benchmark_results.csv"
            ).strip(),
        )
