from __future__ import annotations

import json
import os
import re
import time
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

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "it", "its", "this", "that", "these", "those",
    "not", "no", "do", "does", "did", "has", "have", "had", "can", "could",
    "will", "would", "should", "may", "might", "every", "all", "some",
    "more", "most", "very", "just", "also", "about", "into", "over",
    "after", "before", "than", "then", "they", "them", "their", "you",
    "your", "we", "our", "he", "she", "his", "her",
    "across", "through", "against", "during", "without", "between",
    "within", "while", "where", "when", "what", "which", "who", "how",
    "why", "because", "around",
}
_QUERY_FILLER = {
    "drinking", "eating", "making", "taking", "getting", "using",
    "breaking", "report", "reports", "according", "claim", "claims",
}
# Generic verbs/modifiers that shouldn't anchor query retries or count alone as a topic match.
_WEAK_MATCH_TOKENS = {
    "cause", "causes", "caused", "causing",
    "spread", "spreads", "spreading",
    "cure", "cures", "cured", "curing",
    "power", "powers", "powered",
    "make", "makes", "made", "show", "shows", "say", "says", "said",
    "help", "helps", "link", "linked", "use", "used", "get", "take",
    "city", "cities", "local", "new", "world", "people", "health",
    "hot", "cold", "big", "real", "fake", "true", "false",
    "news", "video", "photo", "image", "post", "viral",
}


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
    if _DISPUTED_RE.search(t):
        return "disputed"
    if _REFUTED_RE.search(t):
        return "refuted"
    if _UNVERIFIED_RE.search(t):
        return "unverified"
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


def _normalize_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def _content_tokens(text: str, *, drop_weak: bool = False) -> list[str]:
    raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())
    seen: set[str] = set()
    out: list[str] = []
    for tok in raw:
        if tok in _STOPWORDS or (drop_weak and (tok in _WEAK_MATCH_TOKENS or tok in _QUERY_FILLER)):
            continue
        if len(tok) < 3 and not any(ch.isdigit() for ch in tok):
            continue
        norm = _normalize_token(tok)
        if drop_weak and norm in _WEAK_MATCH_TOKENS:
            continue
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _build_retry_queries(query: str, max_retries: int = 2) -> list[str]:
    raw = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", (query or "").strip())
    kept: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        low = tok.lower()
        if low in _STOPWORDS or low in _QUERY_FILLER or low in _WEAK_MATCH_TOKENS:
            continue
        if len(low) < 3 and not any(ch.isdigit() for ch in low):
            continue
        norm = _normalize_token(low)
        if norm in seen:
            continue
        seen.add(norm)
        kept.append(tok)

    candidates: list[str] = []
    seen_q: set[str] = {query.strip().lower()}

    def add_cand(tokens: list[str]) -> None:
        if len(tokens) < 2:
            return
        q = " ".join(tokens)
        key = q.lower()
        if key not in seen_q:
            seen_q.add(key)
            candidates.append(q)

    # 1) Prioritize identifiers/numbers/acronyms (e.g., "5G", "COVID-19").
    anchors = [t for t in kept if any(ch.isdigit() for ch in t) or (t.isupper() and len(t) >= 2)]
    if len(anchors) >= 2:
        add_cand(anchors[:3])
    elif len(anchors) == 1 and len(kept) >= 2:
        others = [t for t in kept if t != anchors[0]]
        add_cand([anchors[0], *others[:2]])

    # 2) Compact phrase-edge queries (e.g., "lemon water cancer", "baking soda cancer").
    if len(kept) >= 4:
        add_cand([kept[0], kept[1], kept[-1]])
        add_cand(kept[-3:])
    elif len(kept) >= 2:
        add_cand(kept)

    return candidates[:max_retries]


def _build_query(text: str, max_chars: int = 240) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    first_sent = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
    candidate = first_sent if 30 <= len(first_sent) <= max_chars else cleaned[:max_chars]
    if len(candidate) == max_chars and " " in candidate:
        candidate = candidate.rsplit(" ", 1)[0]
    return candidate.strip()


def _parse_claim_review_response(
    payload: dict[str, Any],
    max_claims: int = 3,
    query: str = "",
    min_ratio: float = 0.40,
) -> FactCheckResult:
    raw_claims = payload.get("claims") or []
    if not isinstance(raw_claims, list) or not raw_claims:
        return FactCheckResult(
            status="unverified",
            detail="No published fact-checks matched this claim.",
        )

    q_tokens = set(_content_tokens(query)) if query else set()
    q_strong = set(_content_tokens(query, drop_weak=True)) if query else set()
    min_overlap = 2 if len(q_tokens) >= 2 else 1
    min_strong = 2 if len(q_strong) >= 2 else len(q_strong)
    scored: list[tuple[int, int, float, int, FactCheckClaim]] = []
    rejected = 0

    for item in raw_claims:
        if not isinstance(item, dict):
            continue
        claim_text = str(item.get("text") or "").strip()
        reviews = item.get("claimReview") or []
        sources: list[FactCheckSource] = []
        verdicts: list[str] = []
        titles: list[str] = []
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
            titles.append(title)
            verdicts.append(_classify_rating(rating))
            sources.append(
                FactCheckSource(title=title, url=url, publisher=publisher, rating=rating)
            )
            if len(sources) >= 3:
                break

        if not sources:
            continue

        if q_tokens:
            target_tokens = set(_content_tokens(claim_text))
            target_strong = set(_content_tokens(claim_text, drop_weak=True))
            if len(target_tokens) < 2 and titles:
                joined = " ".join(titles)
                target_tokens.update(_content_tokens(joined))
                target_strong.update(_content_tokens(joined, drop_weak=True))

            overlap = len(q_tokens & target_tokens)
            strong_overlap = len(q_strong & target_strong)
            q_ratio = overlap / len(q_tokens)
            claim_ratio = overlap / len(target_tokens) if target_tokens else 0.0

            matches_topic = (
                overlap >= min_overlap
                and strong_overlap >= min_strong
                and (q_ratio >= min_ratio or claim_ratio >= 0.50)
            )
            if not matches_topic:
                rejected += 1
                continue
            ratio = max(q_ratio, claim_ratio)
        else:
            overlap = 0
            strong_overlap = 0
            ratio = 1.0

        claim_obj = FactCheckClaim(
            claim=claim_text or "Matched claim",
            verdict=_combine_verdicts(verdicts),
            sources=sources,
        )
        scored.append((strong_overlap, overlap, ratio, len(sources), claim_obj))

    if not scored:
        if rejected:
            return FactCheckResult(
                status="unverified",
                detail=f"Returned {rejected} candidate review(s), but none closely matched this claim.",
            )
        return FactCheckResult(
            status="unverified",
            detail="No verifiable fact-check reviews found for this claim.",
        )

    scored.sort(key=lambda row: (row[0], row[1], row[2], row[3]), reverse=True)
    parsed = [row[4] for row in scored[:max_claims]]
    status = _combine_verdicts([c.verdict for c in parsed])
    return FactCheckResult(
        status=status,
        claims=parsed,
        detail=f"Matched {len(parsed)} published fact-check record(s) via ClaimReview.",
    )


def _fetch_claim_review(
    query: str,
    api_key: str,
    timeout_s: float,
    language_code: str,
) -> tuple[dict[str, Any] | None, str]:
    params = {
        "query": query,
        "key": api_key,
        "pageSize": "10",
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
        return data, ""
    except urllib.error.HTTPError as exc:
        return None, f"Fact-check lookup unavailable (HTTP {exc.code})."
    except (urllib.error.URLError, TimeoutError, OSError):
        return None, "Fact-check lookup timed out or network unavailable."
    except (json.JSONDecodeError, ValueError):
        return None, "Fact-check lookup returned an unreadable response."


def lookup_claim_review(
    query: str,
    api_key: str,
    timeout_s: float = 6.0,
    language_code: str = "",
) -> FactCheckResult:
    deadline = time.monotonic() + max(timeout_s, 1.5)
    data, err = _fetch_claim_review(query, api_key, timeout_s, language_code)
    if err:
        return FactCheckResult(status="unverified", detail=err)

    primary = _parse_claim_review_response(data or {}, query=query)
    if primary.claims:
        return primary

    best_miss = primary
    for retry_q in _build_retry_queries(query):
        remaining = deadline - time.monotonic()
        if remaining < 1.0:
            break
        data_r, err_r = _fetch_claim_review(retry_q, api_key, min(timeout_s, remaining), language_code)
        if err_r or data_r is None:
            continue
        res = _parse_claim_review_response(data_r, query=query)
        if res.claims:
            return res
        if "candidate review(s)" in res.detail and "candidate review(s)" not in best_miss.detail:
            best_miss = res

    return best_miss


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
