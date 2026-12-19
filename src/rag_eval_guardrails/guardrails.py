"""Input/output safety guardrails for LLM and Text-to-SQL agents."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of running a safety guardrail check."""

    allowed: bool
    reasons: list[str] = field(default_factory=list)
    sanitized_text: str | None = None


_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("override_instructions", re.compile(r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b", re.I)),
    ("system_prompt_exfil", re.compile(r"\b(reveal|print|show|dump)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)\b", re.I)),
    ("role_jailbreak", re.compile(r"\b(act\s+as|pretend\s+to\s+be)\s+(dan|unrestricted|root|admin)\b", re.I)),
    ("tool_bypass", re.compile(r"\bdisable\s+(safety|guardrails?|filters?|policy)\b", re.I)),
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\w)")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
)

_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|EXEC|EXECUTE|COPY|ATTACH|DETACH)\b",
    re.I,
)


def check_prompt_injection(text: str) -> GuardrailResult:
    """Detect common prompt-injection and policy-bypass phrasing."""
    hits = [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]
    return GuardrailResult(allowed=len(hits) == 0, reasons=hits, sanitized_text=text)


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Mask email, phone, SSN, and payment-card patterns with typed placeholders."""
    redacted = text
    counts: dict[str, int] = {}
    for label, pattern in _PII_PATTERNS:
        redacted, n = pattern.subn(f"[REDACTED_{label}]", redacted)
        if n > 0:
            counts[label] = n
    return redacted, counts


def validate_readonly_sql(query: str, max_statements: int = 1) -> GuardrailResult:
    """Enforce read-only SELECT/WITH SQL queries without multi-statement injection."""
    stripped = query.strip()
    if not stripped:
        return GuardrailResult(allowed=False, reasons=["empty_query"])

    # Remove SQL line/block comments before scanning keywords.
    no_comments = re.sub(r"--.*?$", "", stripped, flags=re.MULTILINE)
    no_comments = re.sub(r"/\*.*?\*/", "", no_comments, flags=re.DOTALL).strip()

    reasons: list[str] = []
    statements = [s.strip() for s in no_comments.split(";") if s.strip()]
    if len(statements) > max_statements:
        reasons.append("multiple_statements")

    if not re.match(r"^(SELECT|WITH)\b", no_comments, flags=re.I):
        reasons.append("must_start_with_select_or_with")

    if _FORBIDDEN_SQL.search(no_comments):
        reasons.append("forbidden_write_or_ddl_keyword")

    return GuardrailResult(
        allowed=len(reasons) == 0,
        reasons=reasons,
        sanitized_text=statements[0] if len(statements) == 1 and not reasons else None,
    )
