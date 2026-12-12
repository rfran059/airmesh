"""Theme wiring: assets exist, the page loads them, and the switch is accessible."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from airmesh import api

STATIC = Path(__file__).resolve().parent.parent / "static"


def test_index_wires_theme_assets_and_accessible_switch() -> None:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "/static/theme.css" in html
    assert "/static/theme.js" in html
    # the controller is synchronous in <head>, so data-theme is set before first paint
    assert html.index("/static/theme.js") < html.index("<body")
    # the toggle must be a labelled switch, not an unlabelled icon div
    assert 'id="themeToggle"' in html
    assert 'role="switch"' in html
    assert 'aria-label="Light theme"' in html
    assert 'aria-checked="false"' in html
    assert 'name="color-scheme"' in html


def test_theme_css_defines_both_palettes() -> None:
    css = (STATIC / "theme.css").read_text(encoding="utf-8")
    assert ':root{' in css
    assert 'html[data-theme="light"]{' in css
    # light palette must actually override the surface/text tokens
    light = css.split('html[data-theme="light"]{', 1)[1].split("}", 1)[0]
    for token in ("--bg:", "--panel:", "--fg:", "--line:", "--accent:"):
        assert token in light


def test_theme_js_persists_and_follows_os() -> None:
    js = (STATIC / "theme.js").read_text(encoding="utf-8")
    assert "localStorage" in js
    assert "prefers-color-scheme: light" in js
    assert "data-theme" in js
    # an explicit choice must win over the OS listener
    assert "if (!stored())" in js


def test_theme_static_routes_serve_with_correct_types() -> None:
    client = TestClient(api.app)
    page = client.get("/")
    assert page.status_code == 200
    assert "/static/theme.css" in page.text and "/static/theme.js" in page.text

    css = client.get("/static/theme.css")
    assert css.status_code == 200
    assert css.headers["content-type"].startswith("text/css")
    assert 'html[data-theme="light"]' in css.text

    js = client.get("/static/theme.js")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"]
    assert "airmesh.theme" in js.text
