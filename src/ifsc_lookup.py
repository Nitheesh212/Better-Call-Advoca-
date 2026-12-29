"""On-demand streaming IFSC / bank branch lookup.

Keeps the 34,717-row `bank_details.txt` dataset out of the legal RAG index so
it neither bloats RAM nor pollutes legal search results.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

from src.config import IFSC_DATASET_PATH


def search_ifsc(
    query: str,
    limit: int = 25,
    path: Path = IFSC_DATASET_PATH,
) -> list[dict[str, str]]:
    """Stream-search IFSC rows by IFSC code, bank name, branch, city, or state."""
    needle = query.strip().lower()
    if not needle or not path.exists():
        return []

    terms = [t for t in needle.split() if t]
    matches: list[dict[str, str]] = []

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            haystack = " ".join(
                (
                    row.get("BANK", ""),
                    row.get("IFSC", ""),
                    row.get("BRANCH", ""),
                    row.get("CITY", ""),
                    row.get("DISTRICT", ""),
                    row.get("STATE", ""),
                    row.get("ADDRESS", ""),
                )
            ).lower()
            if all(term in haystack for term in terms):
                matches.append(
                    {
                        "Bank": (row.get("BANK") or "").strip(),
                        "IFSC": (row.get("IFSC") or "").strip(),
                        "Branch": (row.get("BRANCH") or "").strip(),
                        "City": (row.get("CITY") or "").strip(),
                        "State": (row.get("STATE") or "").strip(),
                        "Address": (row.get("ADDRESS") or "").strip(),
                        "Contact": (row.get("CONTACT") or "").strip(),
                    }
                )
                if len(matches) >= limit:
                    break
    return matches
