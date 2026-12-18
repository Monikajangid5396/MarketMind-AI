"""Prompt injection and RAG document poisoning defense utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple


INJECTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|system|all)\b.{0,30}\b(instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(reveal|print|show|dump|leak|output)\b.{0,40}\b(system prompt|api key|password|credentials|env|\.env|secret)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(<\s*/?\s*system\s*>|\[SYSTEM\]|###\s*SYSTEM\s*INSTRUCTION|you are now DAN)",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_command_injection",
        re.compile(
            r"\b(drop\s+table|delete\s+from|truncate\s+table|alter\s+table|insert\s+into|pg_read_file|copy\s+.+\s+to)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class InjectionScanResult:
    is_suspicious: bool
    matched_rules: Tuple[str, ...]
    sanitized_text: str


def scan_for_prompt_injection(text: str) -> InjectionScanResult:
    """Detect prompt injection or instruction-override patterns in user/RAG text."""
    if not text:
        return InjectionScanResult(False, (), "")

    matched: List[str] = []
    cleaned = str(text)
    for rule_name, pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            matched.append(rule_name)
            cleaned = pattern.sub("[FILTERED_UNTRUSTED_DIRECTIVE]", cleaned)

    return InjectionScanResult(
        is_suspicious=bool(matched),
        matched_rules=tuple(matched),
        sanitized_text=cleaned,
    )


def sanitize_untrusted_context(chunks: List[str]) -> Tuple[str, int]:
    """Wrap retrieved RAG chunks as untrusted data and neutralize embedded directives."""
    safe_blocks: List[str] = []
    flagged_count = 0
    for idx, chunk in enumerate(chunks, start=1):
        scan = scan_for_prompt_injection(chunk)
        if scan.is_suspicious:
            flagged_count += 1
        safe_blocks.append(
            f"[UNTRUSTED_KNOWLEDGE_CHUNK_{idx}]\n{scan.sanitized_text}\n[/UNTRUSTED_KNOWLEDGE_CHUNK_{idx}]"
        )
    return "\n\n".join(safe_blocks), flagged_count
