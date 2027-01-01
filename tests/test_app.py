"""Tests de démarrage de l'application Streamlit."""

from streamlit.testing.v1 import AppTest

from cardiac_pipeline.config import PROJECT_ROOT

APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"


def test_application_starts_without_error(monkeypatch):
    """Vérifie que l'application démarre sans exception."""
    monkeypatch.syspath_prepend(str(APP_PATH.parent))

    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)

    assert not app.exception


def test_application_contains_three_tabs(monkeypatch):
    """Vérifie la présence des trois onglets de l'application."""
    monkeypatch.syspath_prepend(str(APP_PATH.parent))

    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)

    assert not app.exception

    assert [tab.label for tab in app.tabs] == [
        "Indicateurs",
        "Prédiction",
        "Monitoring",
    ]
