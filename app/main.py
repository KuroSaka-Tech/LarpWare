import asyncio
import io
import time
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from app.config import settings
from app.database import fetch_recent_logs, init_db, log_analysis
from app.factcheck import FactCheckResult, verify_text
from app.inference import engine
from app.provenance import ProvenanceResult, inspect_provenance
from app.security import enforce_access_controls

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    engine.load_models()
    yield


app = FastAPI(title="Multimodal Misinformation & Deepfake API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": str(engine.device),
        "models_loaded": {
            "vision": engine.vision_model is not None,
            "text": engine.text_model is not None,
            "clip": engine.clip_model is not None,
        },
        "security": {
            "ip_whitelist_enabled": settings.enable_ip_whitelist,
            "rate_limit_enabled": settings.enable_rate_limit,
        },
        "fact_check": {
            "enabled": settings.enable_fact_check,
            "claim_review_configured": bool(settings.google_factcheck_api_key.strip()),
        },
    }


@app.get("/api/history")
async def get_history(limit: int = 20, _: str = Depends(enforce_access_controls)):
    return {"items": fetch_recent_logs(min(max(limit, 1), 100))}


@app.post("/api/analyze")
async def analyze_content(
    file: UploadFile | None = File(default=None),
    text: str | None = Form(default=None),
    client_ip: str = Depends(enforce_access_controls),
):
    start_time = time.perf_counter()
    clean_text = text.strip() if text and text.strip() else None

    if file is None and clean_text is None:
        raise HTTPException(status_code=400, detail="Provide at least a file (image/video) or text.")

    visual_prob: float | None = None
    text_prob: float | None = None
    mismatch_prob: float | None = None
    heatmap_b64: str | None = None
    frame_timeline: list[float] | None = None
    key_image: Image.Image | None = None
    file_kind: str | None = None
    provenance: ProvenanceResult | None = None

    if file is not None:
        raw_bytes = await file.read()
        if len(raw_bytes) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb}MB limit.")

        filename = (file.filename or "").lower()
        ext = "." + filename.rsplit(".", 1)[-1] if "." in filename else ""

        if ext in IMAGE_EXTS or (file.content_type or "").startswith("image/"):
            file_kind = "image"
            provenance = inspect_provenance(raw_bytes)
            key_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            visual_prob, heatmap_b64 = engine.score_image(key_image, generate_cam=True)
        elif ext in VIDEO_EXTS or (file.content_type or "").startswith("video/"):
            file_kind = "video"
            visual_prob, frame_timeline, heatmap_b64 = engine.score_video(raw_bytes, suffix=ext or ".mp4")
        else:
            raise HTTPException(status_code=415, detail="Unsupported file format. Use JPG, PNG, WEBP, MP4, MOV, WEBM, MKV, or AVI.")

    if clean_text is not None:
        text_prob = engine.score_text(clean_text)

    if key_image is not None and clean_text is not None:
        mismatch_prob = engine.score_mismatch(key_image, clean_text)

    if file_kind and clean_text:
        media_type = "multimodal"
    elif file_kind:
        media_type = file_kind
    else:
        media_type = "text"

    effective_visual_prob = visual_prob
    if provenance is not None and provenance.status == "ai_metadata_detected":
        effective_visual_prob = max(visual_prob if visual_prob is not None else 0.0, 0.90)

    is_short_caption = file_kind is not None and clean_text is not None and len(clean_text.split()) < 20

    weighted_signals = []
    if effective_visual_prob is not None:
        weighted_signals.append((effective_visual_prob, 0.45))
    if text_prob is not None and not is_short_caption:
        weighted_signals.append((text_prob, 0.35))
    if mismatch_prob is not None:
        weighted_signals.append((mismatch_prob, 0.20))

    total_w = sum(w for _, w in weighted_signals)
    if total_w == 0:
        raise HTTPException(status_code=503, detail="Text misinformation model is not loaded yet.")

    fact_check: FactCheckResult | None = None
    if clean_text is not None:
        fact_check = await asyncio.to_thread(
            verify_text,
            clean_text,
            enabled=settings.enable_fact_check,
            api_key=settings.google_factcheck_api_key.strip(),
            timeout_s=settings.factcheck_timeout_s,
            min_words=settings.factcheck_min_words,
            language_code=settings.factcheck_lang.strip(),
        )

    fake_risk = sum(val * w for val, w in weighted_signals) / total_w
    authenticity_score = int(round((1.0 - fake_risk) * 100))
    if mismatch_prob is not None and mismatch_prob >= 0.70:
        authenticity_score = min(authenticity_score, 69)
    if fact_check is not None and fact_check.status == "refuted":
        authenticity_score = min(authenticity_score, 69)

    if authenticity_score >= 70:
        overall_verdict = "Authentic"
    elif authenticity_score >= 40:
        overall_verdict = "Suspicious"
    else:
        overall_verdict = "Likely Manipulated"

    flags: list[str] = []
    if provenance is not None and provenance.status == "ai_metadata_detected":
        marker_str = ", ".join(provenance.markers)
        flags.append(
            f"PROVENANCE (unverified metadata): {provenance.detail}"
            + (f" ({marker_str})" if marker_str else "")
        )
    elif provenance is not None and provenance.status == "c2pa_present_unverified":
        flags.append(f"PROVENANCE (unverified metadata): {provenance.detail}")

    if visual_prob is not None and visual_prob >= 0.65:
        flags.append(
            "Synthetic generation or manipulation artifacts detected across sampled video frames"
            if file_kind == "video"
            else "Synthetic generation or visual manipulation artifacts detected"
        )
    if text_prob is not None and text_prob >= 0.65:
        if is_short_caption:
            flags.append("Short caption (<20 words): AI-text signal excluded from overall score (low confidence)")
        else:
            flags.append("High probability of AI-generated text detected")
    if mismatch_prob is not None and mismatch_prob >= 0.60:
        flags.append("Out-of-context media: visual content diverges from accompanying claim")
    if fact_check is not None and fact_check.status in {"refuted", "disputed"}:
        pubs = sorted(
            {s.publisher for c in fact_check.claims for s in c.sources if s.publisher}
        )
        pub_str = f" ({', '.join(pubs[:3])})" if pubs else ""
        if fact_check.status == "refuted":
            flags.append(f"FACT CHECK: Published review(s) refute this claim{pub_str}")
        else:
            flags.append(f"FACT CHECK: Published review(s) rate this claim disputed or missing context{pub_str}")

    breakdown = {
        "visual_deepfake_prob": visual_prob,
        "text_misinfo_prob": text_prob,
        "image_text_mismatch": mismatch_prob,
    }
    latency_ms = int((time.perf_counter() - start_time) * 1000)

    log_analysis(
        client_ip=client_ip,
        media_type=media_type,
        overall_verdict=overall_verdict,
        authenticity_score=authenticity_score,
        breakdown=breakdown,
        flags=flags,
        latency_ms=latency_ms,
    )

    return {
        "media_type": media_type,
        "overall_verdict": overall_verdict,
        "authenticity_score": authenticity_score,
        "breakdown": breakdown,
        "flags": flags,
        "provenance": provenance.to_dict() if provenance is not None else None,
        "fact_check": fact_check.to_dict() if fact_check is not None else None,
        "heatmap_base64": heatmap_b64,
        "frame_timeline": frame_timeline,
    }
