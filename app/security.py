import time
from collections import defaultdict, deque
from fastapi import HTTPException, Request
from app.config import settings

_request_log: dict[str, deque[float]] = defaultdict(deque)


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def enforce_access_controls(request: Request) -> str:
    client_ip = get_client_ip(request)

    if settings.enable_ip_whitelist and client_ip not in settings.whitelist_set:
        raise HTTPException(status_code=403, detail=f"IP {client_ip} is not whitelisted.")

    if settings.enable_rate_limit:
        now = time.monotonic()
        window = _request_log[client_ip]
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= settings.rate_limit_per_minute:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again in a minute.")
        window.append(now)

    return client_ip
