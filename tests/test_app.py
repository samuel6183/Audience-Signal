from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_without_exceptions():
    app = AppTest.from_file("app.py", default_timeout=30).run()

    assert not app.exception
    assert any("NEXUS Intelligence" in title.value for title in app.title)
    assert len(app.selectbox) >= 1
    assert len(app.checkbox) >= 1
