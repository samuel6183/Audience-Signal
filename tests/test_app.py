from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_without_exceptions():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=30).run()

    assert not app.exception
    assert any("NEXUS Intelligence" in title.value for title in app.title)
    assert len(app.selectbox) >= 1
    assert len(app.checkbox) >= 1
