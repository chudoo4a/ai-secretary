from __future__ import annotations

from typing import Any

from .pages.chat import render_chat
from .pages.glossary import render_glossary
from .pages.library import render_library
from .pages.overview import render_overview
from .pages.queue import render_queue
from .pages.reports import render_reports
from .pages.settings import render_settings
from .pages.speakers import render_speakers
from .sidebar import check_password, render_sidebar


def render_app(config: dict[str, Any]) -> None:
    check_password(config)
    page = render_sidebar(config)
    if page == "Обзор":
        render_overview(config)
    elif page == "Очередь":
        render_queue(config)
    elif page == "Библиотека":
        render_library(config)
    elif page == "Спикеры":
        render_speakers(config)
    elif page == "Справочник":
        render_glossary(config)
    elif page == "Чат":
        render_chat(config)
    elif page == "Отчёты":
        render_reports(config)
    elif page == "Настройки":
        render_settings(config)
