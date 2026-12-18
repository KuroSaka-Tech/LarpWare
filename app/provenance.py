from dataclasses import dataclass, asdict
import struct
import zlib

PNG_SIG = b"\x89PNG\r\n\x1a\n"
MAX_DECOMP_BYTES = 2_000_000

AI_SOURCE_TOKENS = (
    b"trainedalgorithmicmedia",
    b"compositewithtrainedalgorithmicmedia",
    b"algorithmicmedia",
)
REAL_SOURCE_TOKENS = (b"digitalcapture",)
GENERATOR_TOKENS = (
    b"synthid",
    b"openai",
    b"chatgpt",
    b"dall-e",
    b"midjourney",
    b"firefly",
    b"comfyui",
    b"stable diffusion",
    b"stabilityai",
    b"imagen",
    b"gemini",
    b"google llc",
    b"black forest labs",
    b"flux",
)


@dataclass
class ProvenanceResult:
    status: str  # "ai_metadata_detected" | "c2pa_present_unverified" | "camera_metadata" | "none"
    has_c2pa_container: bool
    signature_verified: bool
    markers: list[str]
    containers: list[str]
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


def _safe_decompress(payload: bytes) -> bytes:
    try:
        return zlib.decompressobj().decompress(payload, MAX_DECOMP_BYTES)
    except zlib.error:
        return b""


def _extract_png_chunks(data: bytes) -> list[tuple[str, bytes]]:
    chunks: list[tuple[str, bytes]] = []
    if not data.startswith(PNG_SIG):
        return chunks
    pos = 8
    total = len(data)
    while pos + 12 <= total:
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8].decode("ascii", errors="replace")
        start = pos + 8
        end = start + length
        if end + 4 > total:
            break
        payload = data[start:end]
        if ctype == "caBX":
            chunks.append(("png:caBX", payload))
        elif ctype == "tEXt":
            chunks.append(("png:tEXt", payload))
        elif ctype == "zTXt":
            _, sep, rest = payload.partition(b"\x00")
            if sep and len(rest) > 1 and rest[0] == 0:
                chunks.append(("png:zTXt", _safe_decompress(rest[1:])))
        elif ctype == "iTXt":
            _, sep, rest = payload.partition(b"\x00")
            if sep and len(rest) >= 2:
                comp_flag = rest[0]
                after = rest[2:]
                _, s1, after = after.partition(b"\x00")
                _, s2, text = after.partition(b"\x00")
                if s1 and s2:
                    raw = _safe_decompress(text) if comp_flag == 1 else text
                    chunks.append(("png:iTXt", raw))
        elif ctype == "IEND":
            break
        pos = end + 4
    return chunks


def _extract_jpeg_segments(data: bytes) -> list[tuple[str, bytes]]:
    segments: list[tuple[str, bytes]] = []
    if not data.startswith(b"\xff\xd8"):
        return segments
    pos = 2
    total = len(data)
    while pos < total:
        if data[pos] != 0xFF:
            break
        while pos < total and data[pos] == 0xFF:
            pos += 1
        if pos >= total:
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            if marker == 0xD9:
                break
            continue
        if pos + 2 > total:
            break
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > total:
            break
        payload = data[pos + 2 : pos + seg_len]
        if marker == 0xEB and payload.startswith(b"JP"):
            segments.append(("jpeg:APP11_JUMBF", payload))
        elif marker == 0xE1:
            segments.append(("jpeg:APP1", payload))
        elif marker == 0xDA:  # Start of Scan (compressed pixel stream begins)
            break
        pos += seg_len
    return segments


def inspect_provenance(image_bytes: bytes) -> ProvenanceResult:
    if image_bytes.startswith(PNG_SIG):
        sections = _extract_png_chunks(image_bytes)
    elif image_bytes.startswith(b"\xff\xd8"):
        sections = _extract_jpeg_segments(image_bytes)
    else:
        sections = []

    containers = sorted({name for name, _ in sections})
    has_c2pa_box = any(name in ("png:caBX", "jpeg:APP11_JUMBF") for name, _ in sections)
    found_markers: set[str] = set()
    ai_source_hit = False
    real_source_hit = False
    generator_hit = False

    for name, payload in sections:
        low = payload.lower()
        is_c2pa_or_text = name != "jpeg:APP1" or b"xmp" in low[:64] or b"c2pa" in low
        if not is_c2pa_or_text:
            continue
        if b"c2pa" in low:
            found_markers.add("c2pa")
        if b"jumb" in low:
            found_markers.add("jumb")
        for tok in AI_SOURCE_TOKENS:
            if tok in low:
                found_markers.add(tok.decode())
                ai_source_hit = True
        for tok in REAL_SOURCE_TOKENS:
            if tok in low:
                found_markers.add(tok.decode())
                real_source_hit = True
        for tok in GENERATOR_TOKENS:
            if tok in low:
                found_markers.add(tok.decode())
                generator_hit = True

    markers = sorted(found_markers)
    if ai_source_hit or (has_c2pa_box and generator_hit) or ("synthid" in found_markers and not real_source_hit):
        return ProvenanceResult(
            status="ai_metadata_detected",
            has_c2pa_container=has_c2pa_box,
            signature_verified=False,
            markers=markers,
            containers=containers,
            detail="Embedded AI-origin metadata found in image container (structural check; signature unverified).",
        )
    if has_c2pa_box and real_source_hit:
        return ProvenanceResult(
            status="camera_metadata",
            has_c2pa_container=True,
            signature_verified=False,
            markers=markers,
            containers=containers,
            detail="C2PA container declares digitalCapture origin (structural check; signature unverified).",
        )
    if has_c2pa_box:
        return ProvenanceResult(
            status="c2pa_present_unverified",
            has_c2pa_container=True,
            signature_verified=False,
            markers=markers,
            containers=containers,
            detail="C2PA/JUMBF container present; inspect manifest cryptographically before finalizing verdict.",
        )
    if generator_hit:
        return ProvenanceResult(
            status="ai_metadata_detected",
            has_c2pa_container=False,
            signature_verified=False,
            markers=markers,
            containers=containers,
            detail="AI generator tag found in image metadata chunk (unverified).",
        )
    return ProvenanceResult(
        status="none",
        has_c2pa_container=False,
        signature_verified=False,
        markers=markers,
        containers=containers,
        detail="No C2PA/AI provenance container found (may be an unwatermarked real photo or a stripped screenshot).",
    )
