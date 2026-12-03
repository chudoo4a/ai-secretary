from __future__ import annotations

from pathlib import Path
from typing import Any

from . import db
from .utils import secure_chmod, slugify


def safe_speaker_sample_path(config: dict[str, Any], file_path: str) -> Path | None:
    try:
        root = db.speaker_samples_dir(config).resolve()
        pth = Path(file_path).expanduser().resolve()
    except Exception:
        return None
    return pth if pth.is_relative_to(root) else None


def save_speaker_sample(config: dict[str, Any], speaker_id: int, upload) -> None:
    samples_dir = db.speaker_samples_dir(config)
    suffix = Path(upload.name).suffix.lower() or ".wav"
    safe = slugify(Path(upload.name).stem) or "sample"
    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = samples_dir / f"speaker_{speaker_id}_{stamp}_{safe}{suffix}"
    data = upload.getvalue()
    max_bytes = 50 * 1024 * 1024
    if len(data) > max_bytes:
        raise ValueError("Файл образца слишком большой (лимит 50 МБ)")
    target.write_bytes(data)
    secure_chmod(target, 0o600)
    mime = upload.type or ""
    try:
        db.add_speaker_sample(config, speaker_id, upload.name, str(target), mime, None)
    except Exception:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        raise
