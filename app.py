from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from secretary import db
from secretary.config import ConfigError, ensure_dirs, load_config
from ui import render_app

os.umask(0o077)
st.set_page_config(page_title="ИИ-секретарь", layout="wide")


def main() -> None:
    try:
        config = load_config()
    except ConfigError as exc:
        st.error(f"Ошибка настроек: {exc}")
        st.stop()
    try:
        ensure_dirs(config)
        db.init_db(config)
    except OSError as exc:
        st.error(f"Ошибка файловой системы: {exc}")
        st.stop()
    render_app(config)


if __name__ == "__main__":
    main()
