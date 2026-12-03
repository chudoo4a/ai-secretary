from __future__ import annotations

from pathlib import Path
from typing import Any


def reports_root(config: dict[str, Any], default_root: Path) -> Path:
    return Path(config.get("reports_dir") or (default_root / "reports")).expanduser().resolve()


def safe_report_path(raw: Any, root: Path) -> Path | None:
    if not raw:
        return None
    try:
        pth = Path(str(raw)).expanduser().resolve()
    except Exception:
        return None
    return pth if pth.is_relative_to(root) else None


def delete_report_files(paths: dict[str, Any] | None, root: Path) -> list[str]:
    errors: list[str] = []
    for key in ("path", "path_docx", "path_pdf"):
        raw = (paths or {}).get(key)
        pth = safe_report_path(raw, root)
        if not pth:
            continue
        try:
            pth.unlink(missing_ok=True)
        except OSError as exc:
            errors.append(f"{pth.name}: {exc}")
    return errors
