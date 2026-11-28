"""Simple pattern-based sensitive-data detection and optional masking.

This is a helpful first-pass detector, not a guarantee that all secrets are found.
Review detected documents before sharing them or indexing confidential content.
"""
from __future__ import annotations
import re
from collections import Counter
from typing import Dict, Tuple

PATTERNS = {
    "Email address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "Phone number": re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s().-]?)?(?:\d[\s().-]?){9,12}\d(?!\w)"),
    "Employee ID": re.compile(r"\b(?:EMP|EID|STAFF|WORKER)[-_ ]?\d{3,12}\b", re.IGNORECASE),
    "Aadhaar-like number": re.compile(r"(?<!\d)(?:\d[ -]?){11}\d(?!\d)"),
    "PAN-like number": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE),
    "API key / secret-like string": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})\b"),
}


def detect_sensitive_data(text: str) -> Dict[str, int]:
    """Return counts of likely sensitive patterns found in text."""
    counts = Counter()
    for label, pattern in PATTERNS.items():
        counts[label] = len(pattern.findall(text or ""))
    return {label: count for label, count in counts.items() if count}


def mask_sensitive_data(text: str) -> Tuple[str, Dict[str, int]]:
    """Mask detected patterns and return (masked_text, detection_counts)."""
    text = text or ""
    counts = detect_sensitive_data(text)
    masked = text
    # Replace more specific/secret-like patterns before generic number patterns.
    for label in ("API key / secret-like string", "Email address", "Employee ID", "PAN-like number", "Aadhaar-like number", "Phone number"):
        pattern = PATTERNS[label]
        masked = pattern.sub(f"[{label.upper()} MASKED]", masked)
    return masked, counts
