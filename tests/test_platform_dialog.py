"""Tests for the platform window. It is not connected to the main window for now."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QLabel

from blackboard.platforms import (
    DEFAULT_KEYS, MB, PLACEMENTS, SPECS_CHECKED, Clip, check_places,
)
from blackboard.ui.platform_dialog import NOTHING_PICKED, PlatformDialog


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def vertical():
    return Clip(1080, 1920, 30.0, 30.0, 20 * MB, "mp4")


def card_texts(dialog):
    texts = []
    for n in range(dialog.cards.count()):
        widget = dialog.cards.itemAt(n).widget()
        texts.append(" ".join(label.text() for label in widget.findChildren(QLabel)))
    return texts


# ---------- the window ----------

def test_it_starts_with_the_default_places_ticked(app):
    dialog = PlatformDialog(vertical())
    assert sorted(dialog.selected_keys()) == sorted(DEFAULT_KEYS)
    assert len(dialog.reports) == len(DEFAULT_KEYS)
    assert dialog.cards.count() == len(DEFAULT_KEYS)


def test_every_place_has_a_check_box(app):
    dialog = PlatformDialog(vertical())
    assert list(dialog.boxes) == [p.key for p in PLACEMENTS]
    assert dialog.boxes["ig_reels"].text() == "Instagram Reels"


def test_the_first_line_describes_the_video(app):
    dialog = PlatformDialog(vertical())
    labels = [label.text() for label in dialog.findChildren(QLabel)]
    assert any("1080x1920 (9:16), 30.00 fps, 30 s, 20 MB" in t for t in labels)


def test_a_given_selection_is_used(app):
    dialog = PlatformDialog(vertical(), selected=["youtube"])
    assert dialog.selected_keys() == ["youtube"]
    assert dialog.cards.count() == 1


def test_ticking_a_box_adds_a_card(app):
    dialog = PlatformDialog(vertical(), selected=["youtube"])
    dialog.boxes["tiktok"].setChecked(True)
    assert sorted(dialog.selected_keys()) == ["tiktok", "youtube"]
    assert dialog.cards.count() == 2
    dialog.boxes["youtube"].setChecked(False)
    assert dialog.cards.count() == 1 and "TikTok" in card_texts(dialog)[0]


def test_the_best_fit_comes_first(app):
    dialog = PlatformDialog(vertical(), selected=["youtube", "ig_reels"])
    first, second = card_texts(dialog)
    assert "Instagram Reels" in first and "Great fit" in first
    assert "YouTube video" in second and "Poor fit" in second


def test_a_card_lists_every_check_with_its_message(app):
    text = card_texts(PlatformDialog(vertical(), selected=["ig_reels"]))[0]
    for name in ("Picture shape", "Resolution", "Length", "Frame rate", "File size", "File type"):
        assert name in text
    text = card_texts(PlatformDialog(vertical(), selected=["youtube"]))[0]
    assert "fills 32 % of the screen" in text


def test_status_is_shown_in_words_and_symbols_not_only_color(app):
    dialog = PlatformDialog(vertical(), selected=["youtube", "ig_reels"])
    text = " ".join(card_texts(dialog))
    assert "✓" in text and "✗" in text and "Great fit" in text and "Poor fit" in text


def test_none_and_all_buttons(app):
    dialog = PlatformDialog(vertical())
    dialog.pick_all(False)
    assert dialog.selected_keys() == [] and dialog.reports == []
    assert dialog.cards.itemAt(0).widget().text() == NOTHING_PICKED
    dialog.pick_all(True)
    assert len(dialog.selected_keys()) == len(PLACEMENTS)
    assert dialog.cards.count() == len(PLACEMENTS)


def test_the_all_and_none_buttons_are_wired(app):
    from PySide6.QtWidgets import QPushButton
    dialog = PlatformDialog(vertical())
    button = {b.text(): b for b in dialog.findChildren(QPushButton)}
    button["None"].click()
    assert dialog.selected_keys() == []
    button["All"].click()
    assert len(dialog.selected_keys()) == len(PLACEMENTS)


def test_the_window_says_when_the_specs_were_checked(app):
    dialog = PlatformDialog(vertical())
    assert any(SPECS_CHECKED in label.text() for label in dialog.findChildren(QLabel))


def test_the_cards_match_the_checker(app):
    dialog = PlatformDialog(vertical(), selected=["ig_reels", "tiktok"])
    expected = check_places(vertical(), ["ig_reels", "tiktok"])
    assert [r.placement.key for r in dialog.reports] == [r.placement.key for r in expected]


def test_a_long_message_wraps(app):
    dialog = PlatformDialog(Clip(1920, 1080, 30.0, 30.0, 20 * MB, "mp4"), selected=["ig_reels"])
    messages = [label for label in dialog.findChildren(QLabel) if "Picture shape" in label.text()]
    assert messages and messages[0].wordWrap()


def test_the_help_text_is_a_tooltip_on_the_first_line(app):
    dialog = PlatformDialog(vertical(), help_text="HELP")
    first = [l for l in dialog.findChildren(QLabel) if l.text().startswith("Checking")][0]
    assert first.toolTip() == "HELP"


# ---------- black bars found while the window is open ----------

from blackboard.platforms import Bars
from blackboard.ui.platform_dialog import SEARCH_FAILED, SEARCHING


def barred_clip():
    return Clip(3840, 2160, 60.0, 42.2, 387 * MB, "mp4", bars=Bars(0, 0, 0.342, 0.342, 16 / 9))


def test_the_window_says_it_is_looking_for_bars(app):
    assert PlatformDialog(vertical(), searching=True).status.text() == SEARCHING
    assert PlatformDialog(vertical()).status.text() == ""


def test_finding_the_bars_updates_the_cards_and_the_first_line(app):
    dialog = PlatformDialog(Clip(3840, 2160, 60.0, 42.2, 387 * MB, "mp4"),
                            selected=["ig_reels", "youtube"], searching=True)
    first = card_texts(dialog)
    assert "Black bars" not in " ".join(first) and "Poor fit" in first[-1]
    dialog.set_clip(barred_clip())
    assert dialog.status.text() == ""
    assert "picture inside black bars 1213x2160 (9:16)" in dialog.intro.text()
    cards = card_texts(dialog)
    assert "Instagram Reels" in cards[0] and "Black bars" in cards[0]
    assert "Works, with caveats" in cards[0]
    assert dialog.cards.count() == 2
    assert sorted(dialog.selected_keys()) == ["ig_reels", "youtube"]


def test_a_failed_search_is_said_plainly(app):
    dialog = PlatformDialog(vertical(), searching=True)
    dialog.search_failed()
    assert dialog.status.text() == SEARCH_FAILED