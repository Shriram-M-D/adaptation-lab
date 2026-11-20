"""Headless smoke tests for the demo app (PRD D-1, D-8): every page renders from the cache
without exceptions, and the Playground reacts to its controls."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
pytestmark = pytest.mark.skipif(not (ROOT / "results" / "demo_cache" / "summary.parquet").exists(),
                                reason="demo cache not exported yet")

PAGES = ["Story.py", "pages/1_Playground.py", "pages/2_Scoreboard.py", "pages/3_Label_Shift_Lab.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(APP / page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.title) == 1


def test_playground_k_slider(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(APP / "pages/1_Playground.py"), default_timeout=60).run()
    at.select_slider(key="k").set_value(512).run()
    assert not at.exception
    assert any("k = 512" in m.value for m in at.markdown)


def test_missing_cache_shows_friendly_error(monkeypatch, tmp_path):
    """D-8: a missing cache renders an error card, never a stack trace."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(APP / "Story.py"), default_timeout=60)
    import sys
    sys.path.insert(0, str(APP))
    import components
    monkeypatch.setattr(components, "CACHE", tmp_path)
    components.load_cache.clear()
    at.run()
    assert not at.exception
    assert len(at.error) >= 1


def test_guided_tour_steps(monkeypatch):
    """D-5: the tour toggles on, shows step 1, and Next advances without errors."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(APP / "Story.py"), default_timeout=60).run()
    at.sidebar.toggle(key="tour_on").set_value(True).run()
    assert not at.exception
    assert any("Step 1/" in i.value for i in at.sidebar.info)
    at.sidebar.button[1].click().run()  # Next ▶
    assert not at.exception
    assert at.session_state["tour_step"] == 1


def test_surprise_me_changes_pair(monkeypatch):
    """Regression: 'Surprise me' set widget state after the widgets existed and crashed with
    StreamlitWidgetAlreadyInstantiatedError. It now uses an on_click callback."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(APP / "pages/1_Playground.py"), default_timeout=60).run()
    before = (at.session_state["pg_source"], at.session_state["pg_target"])
    for _ in range(3):
        at.button(key="surprise").click().run()
        assert not at.exception, [e.value for e in at.exception]
    after = (at.session_state["pg_source"], at.session_state["pg_target"])
    assert after != before
