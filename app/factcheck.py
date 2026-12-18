from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

FACTCHECK_API_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

_UNVERIFIED_RE = re.compile(
    r"\b(unverified|unproven|unsupported|insufficient evidence|no evidence|cannot verify|not enough evidence)\b"
)
_DISPUTED_RE = re.compile(
    r"\b(partly|partially|half[- ]true|mixed|mixture|misleading|missing context|needs context|lacks context|out of context|exaggerated|satire|parody)\b"
)
_REFUTED_RE = re.compile(
    r"\b(false|fake|hoax|debunk\w*|pants on fire|incorrect|fabricated|baseless|inaccurate|not true|untrue|wrong|altered|doctored|manipulated|scam|fiction|myth)\b"
)
_SUPPORTED_RE = re.compile(
    r"\b(true|correct|accurate|verified|confirmed|authentic)\b"
)


@dataclass
class FactCheckSource:
    title: str
    url: str
    publisher: str
    rating: str = ""


@dataclass
class FactCheckClaim:
    claim: str
    verdict: str  # supported | refuted | disputed | unverified
    sources: list[FactCheckSource] = field(default_factory=list)


@dataclass
class FactCheckResult:
    status: str  # supported | refuted | disputed | unverified | skipped
    claims: list[FactCheckClaim] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FallbackVerifier = Callable[[str, float], FactCheckResult]


def _classify_rating(raw: str) -> str:
    t = (raw or "").strip().lower()
    if not t:
        return "unverified"
    if _UNVERIFIED_RE.search(t):
        return "unverified"
    if _DISPUTED_RE.search(t):
        return "disputed"
    if _REFUTED_RE.search(t):
        return "refuted"
    if _SUPPORTED_RE.search(t):
        return "supported"
    return "unverified"


def _combine_verdicts(verdicts: list[str]) -> str:
    active = {v for v in verdicts if v in {"supported", "refuted", "disputed"}}
    if not active:
        return "unverified"
    if "disputed" in active or ("supported" in active and "refuted" in active):
        return "disputed"
    if "refuted" in active:
        return "refuted"
    return "supported"


def _build_query(text: str, max_chars: int = 240) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    # Prefer the first sentence when the input is long.
    first_sent = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
    candidate = first_sent if 30 <= len(first_sent) <= max_chars else cleaned[:max_chars]
    if len(candidate) == max_chars and " " in candidate:
        candidate = candidate.rsplit(" ", 1)[0]
    return candidate.strip()


def _parse_claim_review_response(payload: dict[str, Any], max_claims: int = 3) -> FactCheckResult:
    raw_claims = payload.get("claims") or []
    if not isinstance(raw_claims, list) or not raw_claims:
        return FactCheckResult(
            status="unverified",
            detail="No published fact-checks matched this claim.",
        )

    parsed: list[FactCheckClaim] = []
    for item in raw_claims[:max_claims]:
        if not isinstance(item, dict):
            continue
        claim_text = str(item.get("text") or "").strip()
        reviews = item.get("claimReview") or []
        sources: list[FactCheckSource] = []
        verdicts: list[str] = []
        seen_urls: set[str] = set()

        for rev in reviews:
            if not isinstance(rev, dict):
                continue
            url = str(rev.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            pub = rev.get("publisher") or {}
            publisher = str(pub.get("name") or pub.get("site") or "Unknown publisher").strip()
            title = str(rev.get("title") or publisher).strip()
            rating = str(rev.get("textualRating") or "").strip()
            verdicts.append(_classify_rating(rating))
            sources.append(
                FactCheckSource(title=title, url=url, publisher=publisher, rating=rating)
            )
            if len(sources) >= 3:
                break

        if not sources:
            continue
        parsed.append(
            FactCheckClaim(
                claim=claim_text or "Matched claim",
                verdict=_combine_verdicts(verdicts),
                sources=sources,
            )
        )

    if not parsed:
        return FactCheckResult(
            status="unverified",
            detail="No verifiable fact-check reviews found for this claim.",
        )

    status = _combine_verdicts([c.verdict for c in parsed])
    return FactCheckResult(
        status=status,
        claims=parsed,
        detail=f"Matched {len(parsed)} published fact-check record(s) via ClaimReview.",
    )


def lookup_claim_review(
    query: str,
    api_key: str,
    timeout_s: float = 6.0,
    language_code: str = "",
) -> FactCheckResult:
    params = {
        "query": query,
        "key": api_key,
        "pageSize": "5",
    }
    if language_code:
        params["languageCode"] = language_code
    url = f"{FACTCHECK_API_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "LarpWare/1.0"},
        method="GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        # Never include the request URL since it carries the API key.
        return FactCheckResult(
            status="unverified",
            detail=f"Fact-check lookup unavailable (HTTP {exc.code}).",
        )
    except (urllib.error.URLError, TimeoutError, OSError):
        return FactCheckResult(
            status="unverified",
            detail="Fact-check lookup timed out or network unavailable.",
        )
    except (json.JSONDecodeError, ValueError):
        return FactCheckResult(
            status="unverified",
            detail="Fact-check lookup returned an unreadable response.",
        )

    return _parse_claim_review_response(data)


def verify_text(
    text: str | None,
    *,
    enabled: bool | None = None,
    api_key: str | None = None,
    timeout_s: float | None = None,
    min_words: int = 6,
    language_code: str | None = None,
    fallback_verifier: FallbackVerifier | None = None,
) -> FactCheckResult:
    if enabled is None:
        enabled = os.getenv("ENABLE_FACT_CHECK", "1").strip().lower() not in {"0", "false", "no", "off"}
    if not enabled:
        return FactCheckResult(status="skipped", detail="Fact-check layer disabled.")

    clean = (text or "").strip()
    if not clean or len(clean.split()) < min_words:
        return FactCheckResult(
            status="skipped",
            detail=f"Input shorter than {min_words} words; skipped factual lookup.",
        )

    if timeout_s is None:
        try:
            timeout_s = float(os.getenv("FACTCHECK_TIMEOUT_S", "6.0"))
        except ValueError:
            timeout_s = 6.0

    key = api_key if api_key is not None else os.getenv("GOOGLE_FACTCHECK_API_KEY", "").strip()
    lang = language_code if language_code is not None else os.getenv("FACTCHECK_LANG", "").strip()
    query = _build_query(clean)

    result: FactCheckResult | None = None
    if key:
        result = lookup_claim_review(query, api_key=key, timeout_s=timeout_s, language_code=lang)
        if result.status != "unverified":
            return result

    if fallback_verifier is not None:
        try:
            fb = fallback_verifier(query, timeout_s)
            if fb is not None:
                return fb
        except Exception:
            return result or FactCheckResult(
                status="unverified",
                detail="Fallback fact-check verifier failed.",
            )

    if result is not None:
        return result
    return FactCheckResult(
        status="unverified",
        detail="No fact-check provider configured (set GOOGLE_FACTCHECK_API_KEY or attach a fallback verifier).",
    )
