import json
import sqlite3
from datetime import datetime, timezone
from app.config import settings


def init_db() -> None:
    with sqlite3.connect(settings.db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                client_ip TEXT NOT NULL,
                media_type TEXT NOT NULL,
                overall_verdict TEXT NOT NULL,
                authenticity_score INTEGER NOT NULL,
                visual_deepfake_prob REAL,
                text_misinfo_prob REAL,
                image_text_mismatch REAL,
                flags_json TEXT NOT NULL,
                latency_ms INTEGER NOT NULL
            )
            """
        )
        conn.commit()


def log_analysis(
    *,
    client_ip: str,
    media_type: str,
    overall_verdict: str,
    authenticity_score: int,
    breakdown: dict,
    flags: list[str],
    latency_ms: int,
) -> int:
    with sqlite3.connect(settings.db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analysis_logs (
                created_at, client_ip, media_type, overall_verdict,
                authenticity_score, visual_deepfake_prob, text_misinfo_prob,
                image_text_mismatch, flags_json, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                client_ip,
                media_type,
                overall_verdict,
                authenticity_score,
                breakdown.get("visual_deepfake_prob"),
                breakdown.get("text_misinfo_prob"),
                breakdown.get("image_text_mismatch"),
                json.dumps(flags),
                latency_ms,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_recent_logs(limit: int = 20) -> list[dict]:
    with sqlite3.connect(settings.db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM analysis_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [
        {
            "id": r["id"],
            "created_at": r["created_at"],
            "media_type": r["media_type"],
            "overall_verdict": r["overall_verdict"],
            "authenticity_score": r["authenticity_score"],
            "breakdown": {
                "visual_deepfake_prob": r["visual_deepfake_prob"],
                "text_misinfo_prob": r["text_misinfo_prob"],
                "image_text_mismatch": r["image_text_mismatch"],
            },
            "flags": json.loads(r["flags_json"]),
            "latency_ms": r["latency_ms"],
        }
        for r in rows
    ]
