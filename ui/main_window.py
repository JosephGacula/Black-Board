import colorsys
import os
import textwrap

import cv2
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QFileDialog, QMessageBox,
    QSpinBox, QCheckBox, QComboBox, QStackedWidget,
)

from core.analyze import (
    EXPOSURE_BLOWN_BGR, EXPOSURE_CRUSHED_BGR, analyze_frame, exposure_overlay,
    hue_name,
)
from core.barcode import barcode_columns, brightness_colors, build_barcode
from core.decode import read_frame, DecodeError
from core.explanations import (
    ANALYSIS_HELP, BARCODE_HELP, BRIGHTNESS_BARCODE_HELP, EXPOSURE_HELP, GRID_HELP, MOTION_HELP, FIELD_HELP, HISTOGRAM_HELP, PALETTE_HELP,
    SEGMENT_HELP, SHOTS_HELP, VECTORSCOPE_HELP, WAVEFORM_HELP,
)
from core.motion import build_motion, motion_colors, summarize_motion
from core.probe import probe, ProbeError
from core.shots import detect_segment_shots
from ui.barcode_widget import BarcodeWidget
from ui.histogram_widget import HistogramWidget
from ui.palette_widget import PaletteWidget
from ui.segment_picker import SegmentBand, SegmentPicker, format_time
from ui.shot_list_widget import ShotListWidget
from ui.theme import MUTED
from ui.vectorscope_widget import VectorscopeWidget
from ui.waveform_widget import WaveformWidget
from ui.widget_handler import (
    Card, ChevronButton, ClapperProgressBar, ClickSlider, ElidedLabel, PreviewLabel, StepButton,
)

FIELD_NAMES = ["Codec", "Profile", "Resolution", "Frame rate", "Duration",
               "Frames", "Bitrate", "Pixel format", "Color space",
               "Keyframes", "Average GOP", "Audio", "Audio tracks",
               "Audio codec", "Sample rate", "Channels", "Audio bitrate",
               "Audio length"]

# Rows that describe the audio track itself; they say "n/a" if there is none
AUDIO_DETAIL_FIELDS = ["Audio codec", "Sample rate", "Channels",
                       "Audio bitrate", "Audio length"]

# Rows of the "Frame analysis" panel under the preview
ANALYSIS_NAMES = ["Brightness", "Contrast", "Crushed blacks",
                  "Blown highlights", "Saturation", "Dark areas",
                  "Mid-tones", "Bright areas", "Dominant hue", "Black bars"]

# The charts the drop-down above the chart area can show, in order
SHOT_TABLE_HEIGHT = 150                # rows of the shot list, under the segment analysis
LABEL_UNITS = ["Frames", "Time"]            # how the line under the slider names the position
UNIT_FRAMES, UNIT_TIME = 0, 1
SCOPE_NAMES = ["Luminance histogram", "Waveform", "Color palette", "Vectorscope"]
ONE_VIEW_HEIGHT = 92                  # the least height of a chart shown alone; it grows to fill the card
NO_LIMIT = 16777215                   # Qt's "no maximum size"

# The panel fills this many rows, then starts a new column, so it never
# grows taller however many measurements we add.
ANALYSIS_ROWS = 5

# Side of the little square that shows the dominant hue, in pixels
SWATCH_SIZE = 14

PREVIEW_W, PREVIEW_H = 1280, 720      # the most detail a preview frame is given
WINDOW_W, WINDOW_H = 1290, 900
WINDOW_MARGIN = 12
LEFT_W = 540                 # width of the left column of cards
CARD_INSET = 2 * 12 + 2      # a card's side padding and border
CARD_GAP = 8

# The video's facts are shown in two columns: the video's and the audio's
AUDIO_FIELD_NAMES = ["Audio", "Audio tracks"] + AUDIO_DETAIL_FIELDS

# What the preview says when there is no video
EMPTY_PREVIEW_TEXT = "Open a video, or drop one here"
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".mkv", ".avi")

# Text of the button that starts the color barcode analysis, and of the same
# button while the analysis runs
ANALYZE_TEXT = "Analyze color barcode"
CANCEL_TEXT = "Cancel"
SHOTS_TEXT = "Detect shots"
MOTION_TEXT = "Analyze motion"


# Shows 'unknown' for missing values instead of 'None'.
def fmt(value, template="{}"):
    return "unknown" if value is None else template.format(value)


# Turns a channel count into a label: 1 -> 'Mono', 2 -> 'Stereo', 6 -> '6 channels'.
def channel_label(channels):
    if channels is None:
        return "unknown"
    names = {1: "Mono", 2: "Stereo"}
    return names.get(channels, f"{channels} channels")


# Says in plain words whether the audio and video lengths match.
def audio_length_text(info):
    diff = info.audio_length_diff
    if diff is None:
        return "unknown"
    if info.audio_matches_video:
        return f"Matches video (off by {abs(diff):.2f} s)"
    if diff < 0:
        return f"Audio is {abs(diff):.2f} s shorter"
    return f"Audio is {diff:.2f} s longer"


# Dominant hue text for the panel: 'Purple (275°)', or 'None' if the frame is neutral.
def hue_text(degrees):
    if degrees is None:
        return "None (neutral)"
    return f"{hue_name(degrees)} ({degrees:.0f}\u00b0)"


# Black bars text for the panel: 'None', 'Top/bottom 12.5 %', 'Left 5.0 %'...
def bars_text(bars):
    if not bars.any:
        return "None"

    def pair(first, second, first_name, second_name):
        if not first and not second:
            return None
        if abs(first - second) <= 1.0:                 # same on both sides
            return f"{first_name}/{second_name} {(first + second) / 2:.1f} %"
        parts = [f"{name} {value:.1f} %"
                 for name, value in ((first_name, first), (second_name, second))
                 if value]
        return ", ".join(parts)

    parts = [pair(bars.top, bars.bottom, "top", "bottom"),
             pair(bars.left, bars.right, "left", "right")]
    text = ", ".join(part for part in parts if part)
    return text[0].upper() + text[1:]              # only the first word is capitalized


# The line of numbers under the motion strip.
def motion_text(summary):
    text = (f"Motion: average {summary.average:.1f} % of the picture width per second, "
            f"busiest {summary.peak:.1f} at frame {summary.peak_frame}, "
            f"calmest {summary.calmest:.1f} at frame {summary.calmest_frame}")
    if summary.skipped:
        cuts = "a cut" if summary.skipped == 1 else f"{summary.skipped} cuts"
        text += f" ({cuts} left out)"
    if summary.rough:
        share = round(summary.rough / summary.measured * 100)
        shown = f"{share} %" if share >= 1 else "Under 1 %"      # never say "0 %" when some are rough
        text += (f". {shown} of the strip, shown washed out, is a rough estimate: "
                 f"the footage changes too much between frames to follow")
    return text


# Turns a (B, G, R) color into '#rrggbb', for styling the legend.
def bgr_hex(color):
    blue, green, red = color
    return f"#{red:02x}{green:02x}{blue:02x}"


# Gives the hue at full strength as '#rrggbb', for the little color square.
# It's always fully vivid and bright, so it stays easy to see even when the frame itself is dark.
# (0 is red, 120 green, 240 blue.)
def hue_color(degrees):
    red, green, blue = colorsys.hsv_to_rgb((degrees % 360) / 360, 1.0, 1.0)
    return "#{:02x}{:02x}{:02x}".format(
        round(red * 255), round(green * 255), round(blue * 255))


# Gets the number of the video's last frame, or None if we can't tell.
def last_frame_index(info):
    if info.frame_count:
        return info.frame_count - 1
    if info.duration > 0 and info.fps > 0:
        return max(int(round(info.duration * info.fps)) - 1, 0)
    return None


# Makes a small bold caption that goes above a group of values.
def heading(text):
    label = QLabel(text)
    label.setStyleSheet(f"font-weight: bold; color: {MUTED};")
    return label


# Shrinks an OpenCV frame (a B, G, R array) to fit the preview box. It never enlarges it.
def shrink_for_preview(image):
    h, w = image.shape[:2]
    scale = min(PREVIEW_W / w, PREVIEW_H / h, 1.0)
    if scale < 1.0:
        image = cv2.resize(
            image, (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return image


# Shrinks an OpenCV frame to fit the preview box and turns it into a QImage.
def frame_to_qimage(image):
    image = shrink_for_preview(image)
    h, w = image.shape[:2]
    qimage = QImage(image.data, w, h, image.strides[0], QImage.Format.Format_BGR888)
    return qimage.copy()   # copy, so the QImage owns its pixels


# Runs probe() in the background so the window stays responsive.
class ProbeThread(QThread):
    progress = Signal(int)    # 0-100, or -1 when the amount of work is unknown
    done = Signal(object)     # the finished VideoInfo
    failed = Signal(str)      # an error message to show the user

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            info = probe(self.path, progress=self.progress.emit)
        except ProbeError as e:
            self.failed.emit(str(e))
        except Exception as e:  # anything unexpected: report it, don't hang
            self.failed.emit(f"Unexpected error: {e}")
        else:
            self.done.emit(info)


# Reads one frame in the background, turns it into a QImage and measures it.
class FrameThread(QThread):
    # video path, frame number, QImage, FrameStats (None if measuring failed)
    # and the QImage with exposure warnings painted on (None if that failed)
    loaded = Signal(str, int, object, object, object)
    failed = Signal(str, int, str)      # video path, frame number, message

    def __init__(self, path, index, parent=None):
        super().__init__(parent)
        self.path = path
        self.index = index

    def run(self):
        try:
            frame = read_frame(self.path, self.index)
            shrunk = shrink_for_preview(frame.image)
            image = frame_to_qimage(shrunk)
        except DecodeError as e:
            self.failed.emit(self.path, self.index, str(e))
            return
        except Exception as e:
            self.failed.emit(self.path, self.index, f"Unexpected error: {e}")
            return

        # A problem in the measurements shouldn't stop the picture showing
        try:
            stats = analyze_frame(frame.image)
        except Exception:
            stats = None
        try:
            overlay = frame_to_qimage(exposure_overlay(shrunk))
        except Exception:
            overlay = None
        self.loaded.emit(self.path, self.index, image, stats, overlay)


# Measures the stripes of the color barcode of one segment in the background.
# Every signal carries a generation number, so the window can tell results for the video
# that is open now from late ones for a video it has left.
class BarcodeThread(QThread):
    updated = Signal(int, object)     # generation, the stripes measured so far
    done = Signal(int, object)        # generation, all the stripes
    failed = Signal(int, str)         # generation, an error message

    def __init__(self, generation, path, first, last, parent=None):
        super().__init__(parent)
        self.generation = generation
        self.path = path
        self.first = first
        self.last = last

    def run(self):
        try:
            colors = build_barcode(
                self.path, self.first, self.last,
                on_update=lambda found: self.updated.emit(self.generation, found),
                should_stop=self.isInterruptionRequested,
            )
        except DecodeError as e:
            self.failed.emit(self.generation, str(e))
        except Exception as e:
            self.failed.emit(self.generation, f"Unexpected error: {e}")
        else:
            if not self.isInterruptionRequested():
                self.done.emit(self.generation, colors)


# Finds the shots of one segment in the background. Like the barcode thread, every signal
# carries a generation number so late results from an older run are recognized.
class ShotThread(QThread):
    progress = Signal(int, int)       # generation, percent done
    done = Signal(int, object)        # generation, a SegmentShots
    failed = Signal(int, str)         # generation, an error message

    def __init__(self, generation, path, first, last, fps, parent=None):
        super().__init__(parent)
        self.generation = generation
        self.path = path
        self.first = first
        self.last = last
        self.fps = fps

    def run(self):
        try:
            result = detect_segment_shots(
                self.path, self.first, self.last, self.fps,
                on_progress=lambda percent: self.progress.emit(self.generation, percent),
                should_stop=self.isInterruptionRequested,
            )
        except DecodeError as e:
            self.failed.emit(self.generation, str(e))
        except Exception as e:
            self.failed.emit(self.generation, f"Unexpected error: {e}")
        else:
            if result is not None and not self.isInterruptionRequested():
                self.done.emit(self.generation, result)


# Measures the motion strip of one segment in the background.
class MotionThread(QThread):
    updated = Signal(int, object)     # generation, the values so far
    done = Signal(int, object)        # generation, a MotionData
    failed = Signal(int, str)         # generation, an error message

    def __init__(self, generation, path, first, last, fps, parent=None):
        super().__init__(parent)
        self.generation = generation
        self.path = path
        self.first = first
        self.last = last
        self.fps = fps

    def run(self):
        try:
            data = build_motion(
                self.path, self.first, self.last, self.fps,
                on_update=lambda found: self.updated.emit(self.generation, found),
                should_stop=self.isInterruptionRequested,
            )
        except DecodeError as e:
            self.failed.emit(self.generation, str(e))
        except Exception as e:
            self.failed.emit(self.generation, f"Unexpected error: {e}")
        else:
            if not self.isInterruptionRequested():
                self.done.emit(self.generation, data)


# A label whose text wraps. It always makes itself as tall as the wrapped text needs at its
# current width, so no line is cut off, and never shorter than two lines.
class WrappedLabel(QLabel):
    def __init__(self, text=""):
        super().__init__(text)
        self.setWordWrap(True)

    def fit_height(self):
        two_lines = 2 * self.fontMetrics().lineSpacing() + 2
        self.setMinimumHeight(0)       # the label's own answer can't be below its old minimum
        self.setMinimumHeight(max(two_lines, self.heightForWidth(self.width())))

    def setText(self, text):
        super().setText(text)
        self.fit_height()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_height()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Black Board")
        self.resize(WINDOW_W, WINDOW_H)
        self.setAcceptDrops(True)            # a video can be dropped on the window

        self.probe_thread = None
        self.frame_thread = None
        self.barcode_thread = None
        self.barcode_generation = 0   # which barcode run we are waiting for
        self.barcode_running = False
        self.shots_thread = None
        self.shots_generation = 0     # which shot detection run we are waiting for
        self.shots_running = False
        self.motion_thread = None
        self.motion_generation = 0    # which motion run we are waiting for
        self.motion_running = False
        self.motion_frames = []       # the frame behind each stripe of the motion strip
        self.current_path = ""
        self.info = None          # the VideoInfo of the open video
        self.wanted_index = 0     # the frame the user is asking for
        self.last_requested = -1  # the frame we most recently started loading

        # Wait a moment after the slider stops moving before loading a frame
        self.frame_timer = QTimer(self)
        self.frame_timer.setSingleShot(True)
        self.frame_timer.setInterval(120)
        self.frame_timer.timeout.connect(self.request_frame)

        # --- Top: open button, file name, progress bar ---
        self.open_button = ChevronButton("Open video...", first=True, primary=True, compact=True)
        self.open_button.setToolTip("Choose a video file, or drop one on the window")
        self.open_button.clicked.connect(self.choose_file)

        self.file_label = ElidedLabel("No video selected")
        self.file_label.setStyleSheet(f"color: {MUTED};")

        self.progress_bar = ClapperProgressBar()      # always there, dark until a step runs

        # --- Left: one label per measurement ---
        self.fields = {}
        video_form = QGridLayout()
        audio_form = QGridLayout()
        for form in (video_form, audio_form):
            form.setHorizontalSpacing(10)
            form.setVerticalSpacing(3)
            form.setColumnStretch(2, 1)         # spare width goes to the right
        for name in FIELD_NAMES:
            # Hovering over either the name or the value shows an explanation
            tip = textwrap.fill(FIELD_HELP[name], width=55)
            name_label = QLabel(name + ":")
            name_label.setToolTip(tip)
            name_label.setStyleSheet(f"color: {MUTED};")
            value_label = QLabel("-")
            value_label.setToolTip(tip)
            self.fields[name] = value_label
            form = audio_form if name in AUDIO_FIELD_NAMES else video_form
            row = sum(1 for other in self.fields if (other in AUDIO_FIELD_NAMES)
                      == (name in AUDIO_FIELD_NAMES)) - 1     # this field's row in its column
            form.addWidget(name_label, row, 0)
            form.addWidget(value_label, row, 1)

        # --- Right: frame preview with slider and number box ---
        self.preview = PreviewLabel()
        self.preview.setStyleSheet("background-color: #111; color: #aaa;")

        self.frame_slider = ClickSlider(Qt.Orientation.Horizontal)
        self.frame_spin = QSpinBox()
        # Keep the slider and the number box in step with each other
        self.frame_slider.valueChanged.connect(self.frame_spin.setValue)
        self.frame_spin.valueChanged.connect(self.frame_slider.setValue)
        self.frame_spin.valueChanged.connect(self.on_frame_changed)

        # Choosing a segment: boxes for where it starts and ends, and a band
        # under the slider that lights up the chosen stretch
        segment_tip = textwrap.fill(SEGMENT_HELP, width=55)
        self.segment_band = SegmentBand()
        self.segment_band.setToolTip(segment_tip)
        self.segment_picker = SegmentPicker(show_both=True)
        self.segment_picker.setToolTip(segment_tip)
        self.segment_picker.changed.connect(self.segment_band.set_segment)
        self.segment_picker.start_from_current.connect(self.use_current_as_start)
        self.segment_picker.end_from_current.connect(self.use_current_as_end)

        # Analyzing the segment's colors is a separate step the user starts
        self.analyze_button = StepButton(ANALYZE_TEXT)
        self.analyze_button.setToolTip(textwrap.fill(BARCODE_HELP, width=55))
        self.analyze_button.clicked.connect(self.on_analyze_clicked)
        self.barcode_status = QLabel("")

        # Measuring the motion of the segment is a third step
        motion_tip = textwrap.fill(MOTION_HELP, width=55)
        self.motion_button = StepButton(MOTION_TEXT)
        self.motion_button.setToolTip(motion_tip)
        self.motion_button.clicked.connect(self.on_motion_clicked)
        self.motion_widget = BarcodeWidget()
        self.motion_widget.setToolTip(motion_tip)
        self.motion_widget.seek_requested.connect(self.frame_spin.setValue)
        self.motion_status = WrappedLabel("")      # the line can be long, so it wraps and grows taller
        self.motion_status.setMinimumWidth(100)
        self.motion_status.setToolTip(motion_tip)

        # Finding the shots (cuts) of the segment is another step the user starts
        shots_tip = textwrap.fill(SHOTS_HELP, width=55)
        self.shots_button = StepButton(SHOTS_TEXT)
        self.shots_button.setToolTip(shots_tip)
        self.shots_button.clicked.connect(self.on_shots_clicked)
        self.shots_title = QLabel("Shot list")
        self.shots_title.setToolTip(shots_tip)
        self.shot_list = ShotListWidget(width=None, beside=True, height=SHOT_TABLE_HEIGHT)
        self.shot_list.setToolTip(shots_tip)
        self.shot_list.seek_requested.connect(self.frame_spin.setValue)

        # The segment as a strip of color
        self.barcode_widget = BarcodeWidget()
        self.barcode_widget.setToolTip(textwrap.fill(BARCODE_HELP, width=55))
        self.barcode_widget.seek_requested.connect(self.frame_spin.setValue)

        # The same stripes as gray: how bright each moment is
        self.brightness_widget = BarcodeWidget()
        self.brightness_widget.setToolTip(textwrap.fill(BRIGHTNESS_BARCODE_HELP, width=55))
        self.brightness_widget.seek_requested.connect(self.frame_spin.setValue)

        self.frame_info = QLabel("")
        # The line under the slider can name the position in frames or in time
        self.label_unit = QComboBox()
        self.label_unit.addItems(LABEL_UNITS)
        self.label_unit.setToolTip("Show the position under the slider as a frame number or as a time.")
        self.label_unit.currentIndexChanged.connect(self.on_label_unit_changed)

        # Optional exposure warnings painted on the preview
        self.exposure_check = QCheckBox("Show exposure warnings")
        self.exposure_check.setToolTip(textwrap.fill(EXPOSURE_HELP, width=55))
        self.exposure_check.toggled.connect(self.show_current_picture)
        self.exposure_legend = QLabel(
            f'<span style="color:{bgr_hex(EXPOSURE_CRUSHED_BGR)}">\u25a0</span> crushed blacks'
            f'&nbsp;&nbsp;<span style="color:{bgr_hex(EXPOSURE_BLOWN_BGR)}">\u25a0</span> blown highlights')
        self.exposure_legend.setToolTip(textwrap.fill(EXPOSURE_HELP, width=55))
        self.exposure_legend.hide()

        # Optional grid drawn over the preview (the preview paints it itself)
        self.grid_check = QCheckBox("Show grid")
        self.grid_check.setToolTip(textwrap.fill(GRID_HELP, width=55))
        self.grid_check.toggled.connect(self.preview.set_grid)
        self.normal_picture = None       # the preview as it looks
        self.warning_picture = None      # the same with warnings painted on

        # --- Right, under the preview: measurements for the current frame ---
        self.analysis_title = QLabel("Frame analysis")
        self.analysis_fields = {}
        self.analysis_grid = QGridLayout()
        self.analysis_grid.setHorizontalSpacing(10)

        # A small square showing the dominant hue; it sits right after that
        # row's text, and stays hidden until there is a hue to show
        self.hue_swatch = QLabel()
        self.hue_swatch.setFixedSize(SWATCH_SIZE, SWATCH_SIZE)
        self.hue_swatch.setToolTip(textwrap.fill(ANALYSIS_HELP["Dominant hue"], width=55))
        self.hue_swatch.hide()

        for i, name in enumerate(ANALYSIS_NAMES):
            # Hovering over either the name or the value shows an explanation
            tip = textwrap.fill(ANALYSIS_HELP[name], width=55)
            name_label = QLabel(name + ":")
            name_label.setToolTip(tip)
            name_label.setStyleSheet(f"color: {MUTED};")
            value_label = QLabel("-")
            value_label.setToolTip(tip)
            self.analysis_fields[name] = value_label

            # Each column of the panel uses three grid columns: name, value
            # and a gap before the next column
            row, column = i % ANALYSIS_ROWS, i // ANALYSIS_ROWS * 3
            self.analysis_grid.addWidget(name_label, row, column)
            if name == "Dominant hue":
                # The text and the color square share one cell
                self.hue_cell = QWidget()
                cell_layout = QHBoxLayout(self.hue_cell)
                cell_layout.setContentsMargins(0, 0, 0, 0)
                cell_layout.setSpacing(6)
                cell_layout.addWidget(value_label)
                cell_layout.addWidget(self.hue_swatch)
                cell_layout.addStretch()
                self.analysis_grid.addWidget(self.hue_cell, row, column + 1)
            else:
                self.analysis_grid.addWidget(value_label, row, column + 1)
            self.analysis_grid.setColumnMinimumWidth(column + 2, 28)

        # Spare width goes to the right, so the columns stay together
        last_column = (len(ANALYSIS_NAMES) - 1) // ANALYSIS_ROWS * 3 + 2
        self.analysis_grid.setColumnStretch(last_column, 1)

        # The brightness histogram sits beside the numbers, with its own
        # heading so it lines up with "Frame analysis" on the left
        histogram_tip = textwrap.fill(HISTOGRAM_HELP, width=55)
        waveform_tip = textwrap.fill(WAVEFORM_HELP, width=55)
        self.histogram_widget = HistogramWidget()
        self.histogram_widget.setToolTip(histogram_tip)
        self.waveform_widget = WaveformWidget()
        self.waveform_widget.setToolTip(waveform_tip)
        palette_tip_text = textwrap.fill(PALETTE_HELP, width=55)
        self.palette_widget = PaletteWidget()
        self.palette_widget.set_help(palette_tip_text)
        vectorscope_tip = textwrap.fill(VECTORSCOPE_HELP, width=55)
        self.vectorscope_widget = VectorscopeWidget()
        self.vectorscope_widget.setToolTip(vectorscope_tip)

        # One chart area, with a drop-down above it to pick which chart. The chart
        # is as big as the card around it allows.
        self.chart_views = [self.histogram_widget, self.waveform_widget, self.palette_widget,
                            self.vectorscope_widget]
        self.scope_stack = QStackedWidget()
        self.scope_stack.setMinimumHeight(ONE_VIEW_HEIGHT)
        for view in self.chart_views:
            view.setMinimumHeight(ONE_VIEW_HEIGHT)
            view.setMaximumHeight(NO_LIMIT)
            self.scope_stack.addWidget(view)
        self.scope_tips = [histogram_tip, waveform_tip, palette_tip_text, vectorscope_tip]
        self.scope_selector = QComboBox()
        self.scope_selector.addItems(SCOPE_NAMES)
        self.scope_selector.setStyleSheet("font-weight: bold;")
        for position, tip in enumerate(self.scope_tips):
            self.scope_selector.setItemData(position, tip, Qt.ItemDataRole.ToolTipRole)
        self.scope_selector.setToolTip(histogram_tip)
        self.scope_selector.currentIndexChanged.connect(self.on_scope_changed)

        self.clear_preview()

        # ---- the arrow-shaped buttons along the top: the steps, left to right ----
        steps = QGridLayout()
        steps.setHorizontalSpacing(10)
        steps.setVerticalSpacing(2)
        steps.setContentsMargins(0, 0, 0, 0)
        steps.addWidget(self.open_button, 0, 0)
        steps.addWidget(self.progress_bar, 0, 1)      # the clapper arm, right after Open, to the window's edge
        steps.addWidget(self.file_label, 1, 1)        # the video's path, just below the bar
        steps.setColumnStretch(1, 1)

        # ---- left column: facts about the video, this frame, and the shots ----
        video_column = QVBoxLayout()
        video_column.setSpacing(6)
        video_column.setContentsMargins(0, 0, 0, 0)
        video_column.addWidget(heading("Video"))
        video_column.addLayout(video_form)
        video_column.addStretch(1)
        audio_column = QVBoxLayout()
        audio_column.setSpacing(6)
        audio_column.setContentsMargins(0, 0, 0, 0)
        audio_column.addWidget(heading("Audio"))
        audio_column.addLayout(audio_form)
        audio_column.addStretch(1)
        columns = QHBoxLayout()
        columns.setSpacing(24)
        columns.addLayout(video_column, 1)
        columns.addLayout(audio_column, 1)
        self.details_card = Card("Metadata")
        self.details_card.body.addLayout(columns)

        self.analysis_card = Card("Frame analysis")
        self.analysis_title = self.analysis_card.title_label
        self.analysis_card.add_to_header(self.exposure_legend)
        self.analysis_card.add_to_header(self.exposure_check)
        self.analysis_card.body.addLayout(self.analysis_grid)

        self.shots_card = Card("Shot list")
        self.shots_title = self.shots_card.title_label
        self.shots_title.setToolTip(shots_tip)
        self.shots_card.add_to_header(self.shots_button)
        self.shots_card.body.addWidget(self.shot_list)

        self.views_card = Card("Views")
        self.views_card.add_to_header(self.scope_selector)
        self.views_card.body.addWidget(self.scope_stack)

        left_column = QVBoxLayout()
        left_column.setContentsMargins(0, 0, 0, 0)
        left_column.setSpacing(CARD_GAP)
        left_column.addWidget(self.details_card)
        left_column.addWidget(self.analysis_card)
        left_column.addWidget(self.views_card, 1)          # the chart takes the rest of the column
        left_panel = QWidget()
        left_panel.setLayout(left_column)
        left_panel.setFixedWidth(LEFT_W)

        # ---- right column: the frame, the segment, and what was measured ----
        # The band sits right under the slider and is as wide as it is
        slider_grid = QGridLayout()
        slider_grid.setVerticalSpacing(2)
        slider_grid.addWidget(self.frame_slider, 0, 0)
        slider_grid.addWidget(self.frame_spin, 0, 1)
        slider_grid.addWidget(self.segment_band, 1, 0)

        self.frame_info.setStyleSheet(f"color: {MUTED};")
        info_row = QHBoxLayout()
        info_row.addWidget(self.frame_info, 1)
        info_row.addWidget(self.grid_check)
        info_row.addWidget(self.label_unit)
        self.preview_card = Card()
        self.preview_card.body.addWidget(self.preview, 1)       # the picture takes the spare room
        self.preview_card.body.addLayout(slider_grid)
        self.preview_card.body.addWidget(self.segment_picker)
        self.preview_card.body.addLayout(info_row)

        # One row per measurement of the segment: its name and its strip
        self.strips_card = Card("Segment analysis")
        self.barcode_status.setStyleSheet(f"color: {MUTED};")
        self.strips_card.add_to_header(self.barcode_status)
        strips = QGridLayout()
        strips.setHorizontalSpacing(10)
        strips.setVerticalSpacing(6)
        for row, (name, tip, strip) in enumerate((
                ("Color", BARCODE_HELP, self.barcode_widget),
                ("Brightness", BRIGHTNESS_BARCODE_HELP, self.brightness_widget),
                ("Motion", MOTION_HELP, self.motion_widget))):
            label = QLabel(name)
            label.setToolTip(textwrap.fill(tip, width=55))
            label.setStyleSheet(f"color: {MUTED};")
            strips.addWidget(label, row, 0)
            strips.addWidget(strip, row, 1)
        strips.addWidget(self.analyze_button, 0, 2)       # each button sits by its own strip
        strips.addWidget(self.motion_button, 2, 2)
        strips.addWidget(self.motion_status, 3, 1)
        strips.setColumnStretch(1, 1)
        self.strips_card.body.addLayout(strips)

        right_column = QVBoxLayout()
        right_column.setSpacing(CARD_GAP)
        right_column.addWidget(self.preview_card, 1)       # the picture takes the rest of the column
        right_column.addWidget(self.strips_card)
        right_column.addWidget(self.shots_card)

        body = QHBoxLayout()
        body.setSpacing(CARD_GAP)
        body.addWidget(left_panel, 0)
        body.addLayout(right_column, 1)

        layout = QVBoxLayout()
        layout.setContentsMargins(WINDOW_MARGIN, WINDOW_MARGIN, WINDOW_MARGIN, WINDOW_MARGIN)
        layout.setSpacing(CARD_GAP)
        layout.addLayout(steps)
        layout.addLayout(body, 1)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        # Open at the usual size, or larger if this computer's fonts need more room
        hint = self.minimumSizeHint()
        self.resize(max(WINDOW_W, hint.width()), max(WINDOW_H, hint.height()))

    # ---------- opening a video and probing it ----------

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video", "",
            "Video files (*.mp4 *.mov *.m4v *.mkv *.avi);;All files (*)",
        )
        if not path:
            return  # the user cancelled
        self.open_path(path)

    # Starts reading this video file (chosen in the dialog or dropped onto the window).
    def open_path(self, path):
        self.current_path = path
        self.clear_info()
        self.clear_preview()
        self.file_label.setText(f"Reading {path} ...")
        self.open_button.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.probe_thread = ProbeThread(path, self)
        self.probe_thread.progress.connect(self.on_progress)
        self.probe_thread.done.connect(self.on_done)
        self.probe_thread.failed.connect(self.on_failed)
        self.probe_thread.start()

    # ---------- dropping a video on the window ----------

    # Gives the path of the first video file in what is being dragged, or None.
    @staticmethod
    def dropped_video(mime):
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            path = url.toLocalFile()
            if path and path.lower().endswith(VIDEO_SUFFIXES):
                return path
        return None

    def dragEnterEvent(self, event):
        if self.open_button.isEnabled() and self.dropped_video(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = self.dropped_video(event.mimeData())
        if path and self.open_button.isEnabled():
            event.acceptProposedAction()
            self.open_path(os.path.normpath(path))       # Windows paths use backslashes

    def on_progress(self, percent):
        if percent < 0:
            self.progress_bar.setRange(0, 0)     # busy animation
        else:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(percent)

    def on_done(self, info):
        self.end_probe()
        self.file_label.setText(self.current_path)
        self.show_info(info)
        self.setup_preview(info)

    def on_failed(self, message):
        self.end_probe()
        self.file_label.setText("No video selected")
        QMessageBox.critical(self, "Could not open video", message)

    def end_probe(self):
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.open_button.setEnabled(True)

    def clear_info(self):
        for label in self.fields.values():
            label.setText("-")

    def show_info(self, info):
        f = self.fields
        f["Codec"].setText(info.codec)
        f["Profile"].setText(fmt(info.profile))
        f["Resolution"].setText(info.resolution)
        f["Frame rate"].setText(f"{info.fps:.2f} fps")
        f["Duration"].setText(f"{info.duration:.2f} s")
        f["Frames"].setText(fmt(info.frame_count))
        f["Bitrate"].setText(fmt(None if info.bitrate is None else info.bitrate / 1000,
                                 "{:.0f} kbps"))
        f["Pixel format"].setText(fmt(info.pix_fmt))
        f["Color space"].setText(fmt(info.color_space))
        f["Keyframes"].setText(fmt(info.keyframe_count))
        f["Average GOP"].setText(fmt(info.avg_gop, "{:.1f} frames"))
        f["Audio"].setText("Yes" if info.has_audio else "No")
        f["Audio tracks"].setText(str(info.audio_track_count))

        if not info.has_audio:
            for name in AUDIO_DETAIL_FIELDS:
                f[name].setText("n/a")
            return
        f["Audio codec"].setText(fmt(info.audio_codec))
        f["Sample rate"].setText(
            fmt(None if info.audio_sample_rate is None
                else info.audio_sample_rate / 1000, "{:g} kHz"))
        f["Channels"].setText(channel_label(info.audio_channels))
        f["Audio bitrate"].setText(
            fmt(None if info.audio_bitrate is None
                else info.audio_bitrate / 1000, "{:.0f} kbps"))
        f["Audio length"].setText(audio_length_text(info))

    # ---------- the frame preview ----------

    def clear_preview(self):
        self.info = None
        self.frame_timer.stop()
        self.frame_slider.setEnabled(False)
        self.frame_spin.setEnabled(False)
        self.preview.clear()
        self.preview.setText(EMPTY_PREVIEW_TEXT)
        self.frame_info.setText("")
        self.normal_picture = None
        self.warning_picture = None
        self.exposure_check.setEnabled(False)
        self.grid_check.setEnabled(False)
        self.label_unit.setEnabled(False)
        self.exposure_legend.hide()
        self.stop_barcode()
        self.segment_picker.clear()
        self.segment_band.clear()
        self.barcode_widget.clear("Open a video to see its color barcode")
        self.brightness_widget.clear("Open a video to see its brightness barcode")
        self.barcode_status.setText("")
        self.stop_shots()
        self.shot_list.clear("Open a video to find its shots")
        self.stop_motion()
        self.motion_widget.clear("Open a video to see its motion")
        self.motion_status.setText("")
        self.motion_frames = []
        self.shots_running = False
        self.barcode_running = False
        self.motion_running = False
        self.refresh_controls()
        self.clear_analysis()

    # Shows the little color square for this hue, or hides it for None.
    def set_hue_swatch(self, degrees):
        if degrees is None:
            self.hue_swatch.hide()
            return
        self.hue_swatch.setStyleSheet(
            f"background-color: {hue_color(degrees)}; border: 1px solid #888888;")
        self.hue_swatch.show()

    # Shows the chart that's picked in the drop-down.
    def on_scope_changed(self, position):
        self.scope_stack.setCurrentIndex(position)
        self.scope_selector.setToolTip(self.scope_tips[position])

    def clear_analysis(self):
        for label in self.analysis_fields.values():
            label.setText("-")
        self.histogram_widget.set_histogram(None)
        self.waveform_widget.set_waveform(None)
        self.palette_widget.set_palette(None)
        self.vectorscope_widget.set_vectorscope(None)
        self.set_hue_swatch(None)

    def show_analysis(self, stats):
        if stats is None:
            for label in self.analysis_fields.values():
                label.setText("unavailable")
            self.histogram_widget.set_histogram(None)
            self.waveform_widget.set_waveform(None)
            self.palette_widget.set_palette(None)
            self.vectorscope_widget.set_vectorscope(None)
            self.set_hue_swatch(None)
            return
        self.analysis_fields["Brightness"].setText(f"{stats.brightness:.1f} %")
        self.analysis_fields["Contrast"].setText(f"{stats.contrast:.1f} %")
        self.analysis_fields["Crushed blacks"].setText(f"{stats.crushed_blacks:.1f} %")
        self.analysis_fields["Blown highlights"].setText(f"{stats.blown_highlights:.1f} %")
        self.analysis_fields["Dark areas"].setText(f"{stats.dark_share:.1f} %")
        self.analysis_fields["Mid-tones"].setText(f"{stats.mid_share:.1f} %")
        self.analysis_fields["Bright areas"].setText(f"{stats.bright_share:.1f} %")
        self.analysis_fields["Saturation"].setText(f"{stats.saturation:.1f} %")
        self.analysis_fields["Dominant hue"].setText(hue_text(stats.dominant_hue))
        self.set_hue_swatch(stats.dominant_hue)
        self.analysis_fields["Black bars"].setText(bars_text(stats.black_bars))
        self.histogram_widget.set_histogram(stats.histogram)
        self.waveform_widget.set_waveform(stats.waveform)
        self.palette_widget.set_palette(stats.palette)
        self.vectorscope_widget.set_vectorscope(stats.vectorscope)

    def setup_preview(self, info):
        last = last_frame_index(info)
        if last is None:
            self.preview.setText("Frame preview is not available for this video")
            return

        self.info = info
        self.wanted_index = 0
        self.last_requested = -1
        # Set the range and go back to frame 0 without triggering a load
        for widget in (self.frame_slider, self.frame_spin):
            widget.blockSignals(True)
            widget.setRange(0, last)
            widget.setValue(0)
            widget.blockSignals(False)
        self.frame_slider.setEnabled(True)
        self.frame_spin.setEnabled(True)
        self.exposure_check.setEnabled(True)
        self.grid_check.setEnabled(True)
        self.label_unit.setEnabled(True)
        has_time = info.fps > 0                  # without a frame rate there is no time to show
        self.label_unit.model().item(UNIT_TIME).setEnabled(has_time)
        if not has_time:
            self.label_unit.setCurrentIndex(UNIT_FRAMES)
        self.update_frame_label(0)
        self.preview.setText("Loading frame...")
        self.request_frame()

        # The whole video is selected to begin with; nothing is analyzed
        # until the user presses the button
        self.segment_picker.set_video(last + 1, self.info.fps)
        self.segment_band.set_total(last + 1)
        self.barcode_widget.clear("Choose a segment, then press Analyze")
        self.brightness_widget.clear("The brightness barcode appears with the color barcode")
        self.barcode_status.setText("")
        self.shot_list.clear("Press Detect shots to find the cuts")
        self.motion_widget.clear("Press Analyze motion to measure it")
        self.motion_status.setText("")
        self.motion_frames = []
        self.refresh_controls()

    # ---------- choosing a segment and analyzing its color barcode ----------

    def use_current_as_start(self):
        if self.info is not None:
            self.segment_picker.set_first(self.wanted_index)

    def use_current_as_end(self):
        if self.info is not None:
            self.segment_picker.set_last(self.wanted_index)

    # The one Analyze button: starts the analysis, or cancels it while it runs.
    def on_analyze_clicked(self):
        if self.barcode_running:
            self.cancel_barcode()
        elif self.info is not None:
            first, last = self.segment_picker.segment()
            self.start_barcode(first, last)

    # Starts measuring the barcode of frames first..last in the background.
    def start_barcode(self, first, last):
        self.stop_barcode()
        total = barcode_columns(first, last)
        self.barcode_widget.begin(first, last, total, "Building the color barcode...")
        self.barcode_widget.set_position(self.wanted_index)
        self.brightness_widget.begin(first, last, total, "Building the brightness barcode...")
        self.brightness_widget.set_position(self.wanted_index)
        self.barcode_running = True
        self.refresh_controls()                     # the segment stays put meanwhile
        self.barcode_status.setText(f"Analyzing frames {first} to {last}...")
        thread = BarcodeThread(self.barcode_generation, self.current_path,
                               first, last, self)
        thread.updated.connect(self.on_barcode_updated)
        thread.done.connect(self.on_barcode_done)
        thread.failed.connect(self.on_barcode_failed)
        self.barcode_thread = thread
        # Low priority, so the slider and the preview stay quick meanwhile
        thread.start(QThread.Priority.LowPriority)

    # Stops any barcode that's being measured. Its late results are ignored.
    def stop_barcode(self):
        self.barcode_generation += 1
        if self.barcode_thread is not None and self.barcode_thread.isRunning():
            self.barcode_thread.requestInterruption()

    # The user pressed Cancel: drops the half-finished barcode.
    def cancel_barcode(self):
        self.stop_barcode()
        self.end_barcode_run()
        self.barcode_widget.clear("Cancelled. Press Analyze to build it.")
        self.brightness_widget.clear("Cancelled. Press Analyze to build it.")
        self.barcode_status.setText("Cancelled")

    # Goes back to the state where a new analysis can be started.
    def end_barcode_run(self):
        self.barcode_running = False
        self.refresh_controls()

    # Switches the segment boxes and the three buttons on or off. Only one analysis runs
    # at a time, because all of them read the video.
    def refresh_controls(self):
        is_open = self.info is not None
        running = {"barcode": self.barcode_running, "shots": self.shots_running,
                   "motion": self.motion_running}

        def free_for(name):
            return is_open and not any(on for key, on in running.items() if key != name)

        self.segment_picker.setEnabled(is_open and not any(running.values()))
        self.analyze_button.setEnabled(free_for("barcode"))
        self.shots_button.setEnabled(free_for("shots"))
        self.motion_button.setEnabled(free_for("motion"))
        self.analyze_button.setText(CANCEL_TEXT if self.barcode_running else ANALYZE_TEXT)
        self.shots_button.setText(CANCEL_TEXT if self.shots_running else SHOTS_TEXT)
        self.motion_button.setText(CANCEL_TEXT if self.motion_running else MOTION_TEXT)
        self.analyze_button.set_busy(self.barcode_running)
        self.shots_button.set_busy(self.shots_running)
        self.motion_button.set_busy(self.motion_running)

    # ---------- measuring the motion of the segment ----------

    # The one motion button: starts measuring motion, or cancels while it runs.
    def on_motion_clicked(self):
        if self.motion_running:
            self.cancel_motion()
        elif self.info is not None:
            first, last = self.segment_picker.segment()
            self.start_motion(first, last)

    # Starts measuring the motion of frames first..last in the background.
    def start_motion(self, first, last):
        self.stop_motion()
        if last <= first:
            self.motion_widget.clear("Motion needs a segment of at least two frames")
            self.motion_status.setText("")
            return
        total = barcode_columns(first, last)
        self.motion_widget.begin(first, last, total, "Measuring the motion...")
        self.motion_widget.set_position(self.wanted_index)
        self.motion_status.setText("")
        self.motion_running = True
        self.refresh_controls()
        thread = MotionThread(self.motion_generation, self.current_path,
                              first, last, self.info.fps, self)
        thread.updated.connect(self.on_motion_updated)
        thread.done.connect(self.on_motion_done)
        thread.failed.connect(self.on_motion_failed)
        self.motion_thread = thread
        thread.start(QThread.Priority.LowPriority)

    # Stops any motion measurement. Its late results are ignored.
    def stop_motion(self):
        self.motion_generation += 1
        if self.motion_thread is not None and self.motion_thread.isRunning():
            self.motion_thread.requestInterruption()

    def cancel_motion(self):
        self.stop_motion()
        self.motion_running = False
        self.refresh_controls()
        self.motion_widget.clear("Cancelled. Press Analyze motion to measure it.")
        self.motion_status.setText("")

    def on_motion_updated(self, generation, values):
        if generation == self.motion_generation:
            self.motion_widget.set_colors(motion_colors(values))
            self.motion_status.setText(
                f"Measuring the motion: {len(values)} of {self.motion_widget.total} stripes")

    def on_motion_done(self, generation, data):
        if generation == self.motion_generation:
            self.motion_running = False
            self.refresh_controls()
            self.motion_frames = list(data.frames)
            self.motion_widget.set_colors(motion_colors(data.values, rough=data.rough))
            try:
                summary = summarize_motion(data)
            except ValueError:
                self.motion_status.setText("No motion could be measured in this segment")
                return
            self.motion_status.setText(motion_text(summary))

    def on_motion_failed(self, generation, message):
        if generation == self.motion_generation:
            self.motion_running = False
            self.refresh_controls()
            self.motion_widget.set_message("The motion is not available for this segment")
            self.motion_status.setText("")

    # ---------- finding the shots of the segment ----------

    # The one shots button: starts finding shots, or cancels while it runs.
    def on_shots_clicked(self):
        if self.shots_running:
            self.cancel_shots()
        elif self.info is not None:
            first, last = self.segment_picker.segment()
            self.start_shots(first, last)

    # Starts finding the shots of frames first..last in the background.
    def start_shots(self, first, last):
        self.stop_shots()
        self.segment_band.set_cuts([])
        self.shot_list.clear("Looking for cuts... 0 %")
        self.shots_running = True
        self.refresh_controls()
        thread = ShotThread(self.shots_generation, self.current_path,
                            first, last, self.info.fps, self)
        thread.progress.connect(self.on_shots_progress)
        thread.done.connect(self.on_shots_done)
        thread.failed.connect(self.on_shots_failed)
        self.shots_thread = thread
        thread.start(QThread.Priority.LowPriority)

    # Stops any shot detection. Its late results are ignored.
    def stop_shots(self):
        self.shots_generation += 1
        if self.shots_thread is not None and self.shots_thread.isRunning():
            self.shots_thread.requestInterruption()

    def cancel_shots(self):
        self.stop_shots()
        self.shots_running = False
        self.refresh_controls()
        self.shot_list.clear("Cancelled. Press Detect shots to try again.")

    def on_shots_progress(self, generation, percent):
        if generation == self.shots_generation:
            self.shot_list.set_message(f"Looking for cuts... {percent} %")

    def on_shots_done(self, generation, result):
        if generation == self.shots_generation:
            self.shots_running = False
            self.refresh_controls()
            self.shot_list.set_shots(result.shots, result.summary,
                                     result.first, result.last)
            self.shot_list.set_position(self.wanted_index)
            self.segment_band.set_cuts(result.cuts)

    def on_shots_failed(self, generation, message):
        if generation == self.shots_generation:
            self.shots_running = False
            self.refresh_controls()
            self.shot_list.clear("The shots could not be found for this segment")

    def on_barcode_updated(self, generation, colors):
        if generation == self.barcode_generation:
            self.barcode_widget.set_colors(colors)
            self.brightness_widget.set_colors(brightness_colors(colors))
            self.barcode_status.setText(
                f"Analyzing frames {self.barcode_widget.first_frame} to "
                f"{self.barcode_widget.last_frame}: {len(colors)} of "
                f"{self.barcode_widget.total} stripes")

    def on_barcode_done(self, generation, colors):
        if generation == self.barcode_generation:
            self.barcode_widget.set_colors(colors)
            self.brightness_widget.set_colors(brightness_colors(colors))
            self.end_barcode_run()
            self.barcode_status.setText(
                f"Color barcode of frames {self.barcode_widget.first_frame} to "
                f"{self.barcode_widget.last_frame}")

    def on_barcode_failed(self, generation, message):
        if generation == self.barcode_generation:
            self.end_barcode_run()
            self.barcode_widget.set_message("The color barcode is not available for this segment")
            self.brightness_widget.set_message("The brightness barcode is not available for this segment")
            self.barcode_status.setText("The analysis failed")

    def update_frame_label(self, index):
        last = self.frame_slider.maximum()
        fps = self.info.fps if self.info is not None else 0.0
        if self.label_unit.currentIndex() == UNIT_TIME and fps > 0:
            self.frame_info.setText(
                f"{format_time(index / fps)} of {format_time(last / fps)}   |   frame {index}")
        else:
            seconds = index / fps if fps > 0 else 0.0
            self.frame_info.setText(f"Frame {index} of {last}   |   {seconds:.2f} s")

    def on_label_unit_changed(self, position):
        if self.info is not None:
            self.update_frame_label(self.frame_slider.value())

    def on_frame_changed(self, index):
        if self.info is None:
            return
        self.wanted_index = index
        self.barcode_widget.set_position(index)
        self.brightness_widget.set_position(index)
        self.motion_widget.set_position(index)
        self.segment_band.set_position(index)
        self.shot_list.set_position(index)
        self.update_frame_label(index)       # update the text right away
        self.frame_timer.start()             # load the image once it settles

    def request_frame(self):
        if self.info is None:
            return
        if self.frame_thread is not None and self.frame_thread.isRunning():
            return   # on_frame_thread_finished will load the latest request
        self.start_frame_thread()

    def start_frame_thread(self):
        self.last_requested = self.wanted_index
        thread = FrameThread(self.current_path, self.wanted_index, self)
        thread.loaded.connect(self.on_frame_loaded)
        thread.failed.connect(self.on_frame_failed)
        thread.finished.connect(self.on_frame_thread_finished)
        self.frame_thread = thread
        thread.start()

    def on_frame_thread_finished(self):
        # If the user moved on while that frame was loading, load the new one
        if self.info is not None and self.wanted_index != self.last_requested:
            self.start_frame_thread()

    def on_frame_loaded(self, path, index, image, stats, overlay=None):
        if path != self.current_path:
            return   # a late result for a video that is no longer open
        self.normal_picture = QPixmap.fromImage(image)
        self.warning_picture = None if overlay is None else QPixmap.fromImage(overlay)
        self.show_current_picture()
        self.show_analysis(stats)

    # Shows the preview, with exposure warnings if the box is ticked.
    def show_current_picture(self):
        warnings_on = self.exposure_check.isChecked()
        self.exposure_legend.setVisible(warnings_on and self.normal_picture is not None)
        if self.normal_picture is None:
            return
        use_warnings = warnings_on and self.warning_picture is not None
        self.preview.setPixmap(self.warning_picture if use_warnings
                               else self.normal_picture)

    def on_frame_failed(self, path, index, message):
        if path != self.current_path:
            return
        self.clear_analysis()
        self.normal_picture = None
        self.warning_picture = None
        self.exposure_legend.hide()
        self.preview.clear()
        self.preview.setText(f"Could not read frame {index}.\n{message}")

    def closeEvent(self, event):
        # Don't close the window while a background thread is still working
        self.stop_barcode()
        self.stop_shots()
        self.stop_motion()
        for thread in self.findChildren(QThread):
            if thread.isRunning():
                thread.wait()
        event.accept()