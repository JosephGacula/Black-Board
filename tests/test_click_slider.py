"""Tests for the frame slider that jumps to the spot you click."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionSlider

from blackboard.ui import theme
from blackboard.ui.main_window import MainWindow
from blackboard.ui.widgets import ClickSlider


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def make_slider(app, width=600, high=1000):
    slider = ClickSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, high)
    slider.resize(width, 24)
    slider.show()
    app.processEvents()
    return slider


def handle_rect(slider):
    option = QStyleOptionSlider()
    slider.initStyleOption(option)
    return slider.style().subControlRect(
        QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, slider)


def click_at(slider, fraction):
    x = round(slider.width() * fraction)
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     QPoint(x, slider.height() // 2))


@pytest.mark.parametrize("fraction", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_clicking_the_track_jumps_there(app, fraction):
    slider = make_slider(app)
    slider.setValue(500 if fraction > 0.5 else 1000)       # start well away from the click
    click_at(slider, fraction)
    assert abs(slider.value() - fraction * 1000) <= 40      # within 4 % of the range


def test_clicking_near_the_ends_reaches_the_ends(app):
    slider = make_slider(app)
    slider.setValue(500)
    click_at(slider, 0.0)
    assert slider.value() <= 20
    slider.setValue(500)
    click_at(slider, 1.0)
    assert slider.value() >= 980


def test_clicking_the_handle_does_not_move_it(app):
    slider = make_slider(app)
    slider.setValue(500)
    app.processEvents()
    spot = handle_rect(slider).center()
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, spot)
    assert slider.value() == 500


def test_dragging_after_a_click_carries_on(app):
    slider = make_slider(app)
    slider.setValue(0)
    y = slider.height() // 2
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     QPoint(round(slider.width() * 0.25), y))
    QTest.mouseMove(slider, QPoint(round(slider.width() * 0.75), y))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       QPoint(round(slider.width() * 0.75), y))
    assert abs(slider.value() - 750) <= 60


def test_a_disabled_slider_ignores_clicks(app):
    slider = make_slider(app)
    slider.setValue(100)
    slider.setEnabled(False)
    click_at(slider, 0.8)
    assert slider.value() == 100


def test_it_works_with_the_dark_theme_too(app):
    old_style, old_sheet = app.style().objectName(), app.styleSheet()
    theme.apply_theme(app)
    try:
        slider = make_slider(app)
        slider.setValue(1000)
        click_at(slider, 0.3)
        assert abs(slider.value() - 300) <= 40
    finally:
        app.setStyleSheet(old_sheet)
        app.setStyle(old_style)


def test_the_main_window_frame_slider_jumps_to_the_click(app):
    window = MainWindow()
    window.resize(1300, 850)
    window.show()
    app.processEvents()
    slider = window.frame_slider
    assert isinstance(slider, ClickSlider)
    slider.setEnabled(True)
    slider.setRange(0, 5440)
    window.frame_spin.setRange(0, 5440)             # the number box has the same range
    slider.setValue(0)
    app.processEvents()
    click_at(slider, 0.5)
    assert abs(slider.value() - 2720) <= 220
    assert window.frame_spin.value() == slider.value()      # the number box follows