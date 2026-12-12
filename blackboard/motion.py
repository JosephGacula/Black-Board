# Motion: how much things move in the picture.
#
# Two neighboring frames are compared with optical flow, which works out how far every part of the
# picture moved from one frame to the next. The average distance, as a share of the picture's width
# and scaled to one second, is the motion of that moment. 10% per second means things cross a tenth
# of the picture's width in a second. It doesn't depend on the frame rate or the resolution of the
# video.
#
# Like the color barcode, a segment is sampled at evenly spaced moments. Each moment compares one
# frame with the next one and becomes one stripe of the motion strip.
#
# Flow can only follow things that keep their look while they move. It can't follow a cut, where the
# picture is replaced, or footage that changes completely from frame to frame, like flames, smoke,
# water spray or a strobe. To tell them apart, a moment that can't be followed is checked against
# the pair of frames next to it. If that pair follows normally, the first pair held a cut and gets
# left out. If it can't be followed either, the footage itself is chaotic, so the moment is kept
# with a rough estimate (the average distance the flow found) and marked as rough.

from dataclasses import dataclass

import cv2
import numpy as np

from blackboard.analyze import black_bar_lines, crop_bars, luma, prepare
from blackboard.barcode import BARCODE_COLUMNS, UPDATE_EVERY, sample_indices
from blackboard.decode import DecodeError, read_frames

# Frames are shrunk to this width before the flow is measured. It makes the
# measurement fast and hides film grain and compression noise.
MOTION_WIDTH = 160

# On the strip, this much motion (% of the width per second) is the brightest
# color. Anything faster is drawn the same.
MOTION_FULL = 50.0

# Flow cannot follow a picture that has changed completely. After moving the
# second frame back along the flow it should look like the first one. If the
# frames differed by at least this many brightness levels (out of 255) and
# the flow removed less than 40% of the difference, the two frames are not
# the same scene seen a moment later, and no motion is reported.
UNRELATED_DIFFERENCE = 10.0
UNRELATED_RATIO = 0.6

# A stripe that is only a rough estimate is drawn this much washed out
ROUGH_WASH = 0.5
ROUGH_GRAY = 110

# The color of a stripe where no motion could be measured (a cut)
UNKNOWN_BGR = (68, 68, 68)

# Colors of the strip, from still to fast: blue, light blue, yellow, orange, red.
# They are given as (blue, green, red).
_STOPS = np.array([
    (180, 117, 69), (219, 191, 145), (144, 224, 254), (89, 141, 252), (39, 48, 215),
], dtype=float)


# Gives the motion between two neighboring frames in % of the picture width per second, or None if
# the flow can't follow the change (a cut, or footage that changes completely from frame to frame).
# Black bars are cut off first (the bars of the first frame are used for both), so they don't count
# as picture that doesn't move.
def motion_between(first, second, fps):
    if first.shape != second.shape: # Checks if the 2 frames are the same size
        raise ValueError("The two frames must be the same size.")
    value, followed = measure_pair(prepare(first), prepare(second), fps)
    return value if followed else None

# An arrow between frames is larger for say a person walking rather than the background behind them
# Motion is basically just the average arrow length / picture width x fps
# Returns a single decimal number that represents the motion between 2 frames in %
# motion_between just checks the sizes and hands the work over to measure_pair

# GENERAL PROCESS
# Check the two frames for size,
# Shrinks the frames,
# Cuts off black bars
# turns them gray
# runs optical flow
# Checks to see if the arrows make sense or if its a cut
# Average the lengths of the arrows
# return the answer

# Measures two neighboring frames that were already shrunk with prepare(). Returns
# (motion, followed). motion is the average distance the flow found, in % of the picture width per
# second. followed says whether the flow explains how the first frame became the second. When it's
# False, the motion is only a rough estimate, or meaningless if it was a cut.
def measure_pair(small_first, small_second, fps):
    if small_first.shape != small_second.shape:
        raise ValueError("The two frames must be the same size.")
    if fps <= 0:
        raise ValueError("The frame rate must be above 0.")
    lines = black_bar_lines(luma(small_first))
    picture_first = crop_bars(small_first, lines)
    picture_second = crop_bars(small_second, lines)
    gray_first = _gray_small(picture_first)
    gray_second = _gray_small(picture_second)
    flow = cv2.calcOpticalFlowFarneback(
        gray_first, gray_second, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    followed = not _unrelated(gray_first, gray_second, flow)
    distance = float(np.hypot(flow[..., 0], flow[..., 1]).mean())
    return distance / gray_first.shape[1] * 100 * fps, followed

# Takes 2 shrunk frames and the frame rate
# Crops the black bars, makes the frame gray, runs optical flow
# Checks to see if the optical flow makes sense
# Returns average movement in % of width per second, and a boolean for if the flow explained the change


# True when the flow doesn't explain how the first frame became the second: they're different
# scenes, or things moved too far to follow. It moves the second frame back along the flow arrows
# and compares it to the first (UNRELATED_DIFFERENCE and UNRELATED_RATIO decide how strict that is).
def _unrelated(gray_first, gray_second, flow):
    height, width = gray_first.shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32),
                                 np.arange(height, dtype=np.float32))
    moved_back = cv2.remap(gray_second, grid_x + flow[..., 0], grid_y + flow[..., 1],
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    first = gray_first.astype(np.float32)
    before = float(np.abs(first - gray_second).mean())
    after = float(np.abs(first - moved_back).mean())
    return before >= UNRELATED_DIFFERENCE and after >= UNRELATED_RATIO * before

# Helper, takes two gray frames and flow arrows, and checks to see if the flow makes sense

def _gray_small(picture):
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if width > MOTION_WIDTH:
        gray = cv2.resize(gray, (MOTION_WIDTH, max(1, round(height * MOTION_WIDTH / width))),
                          interpolation=cv2.INTER_AREA)
    return gray

# Helper, shrinks the frame and makes it grey


# Picks the first frame of each pair that gets compared. These are the same frames the color barcode
# samples (sample_indices). Each pair is the frame and the one after it, except the last frame of
# the segment, which is paired with the one before it so both frames stay inside the segment.
# A segment needs at least two frames.
def motion_starts(first, last, columns=BARCODE_COLUMNS):
    if last <= first:
        raise ValueError("Motion needs at least two frames.")
    return [min(start, last - 1) for start in sample_indices(first, last, columns)]


# Picks what frames to measure and how many stripes, similar to color bar code

# The motion of a segment, one value per stripe.
# Container with three parallel lists, the first frame of each pair, the motion values, and the rough boolean for chaotic footage
@dataclass(frozen=True)
class MotionData:
    frames: list           # the first frame of the pair behind each stripe
    values: np.ndarray     # % of width per second; NaN where it was a cut
    rough: np.ndarray = None   # True where the value is only a rough estimate

    def rough_flags(self):
        if self.rough is None:
            return np.zeros(len(self.values), bool)
        return np.asarray(self.rough, bool)


# Measures the pair (start, start + 1) for each number in `starts`. Returns
# {start: (motion, followed)} for the pairs that were read. If should_stop() says so, it returns the
# pairs measured so far. If frames can't be read partway through, it returns the ones before that,
# and only raises DecodeError if there are none.
def _pair_results(path, starts, fps, should_stop=None, on_each=None):
    wanted = set(starts)
    needed = sorted(wanted | {start + 1 for start in starts})
    results = {}
    previous = None                     # (number, shrunk picture) of the last frame
    try:
        for frame in read_frames(path, needed):
            small = prepare(frame.image)
            if (previous is not None and previous[0] in wanted
                    and previous[0] + 1 == frame.index):
                results[previous[0]] = measure_pair(previous[1], small, fps)
                if on_each is not None:
                    on_each(previous[0], results)
                if should_stop is not None and should_stop():
                    break
            previous = (frame.index, small)
    except DecodeError:
        if not results:
            raise
    return results

# Takes the video file, runs the helpers on each pair, and hands off a list of the frame pairs and whether the motion is followed


# Measures the motion of each stripe of a segment and returns a MotionData. on_update(values_so_far)
# gets called every few stripes, and should_stop() is checked after every stripe, like in
# barcode.build_barcode. If frames can't be read partway through, the stripes measured so far are
# given, and DecodeError is only raised if not even one stripe could be measured.
#
# A stripe whose pair the flow can't follow is checked against the pair beside it (the next one, or
# the one before it at the end of the segment). If that pair is followed, the first held a cut and
# the stripe is NaN. If not, the footage is chaotic, so the stripe keeps the flow's rough estimate
# and is marked in `rough`. When a segment is too short to have a neighboring pair, that stripe
# counts as a cut.
def build_motion(path, first, last, fps, columns=BARCODE_COLUMNS,
                 on_update=None, should_stop=None):
    starts = sorted(set(motion_starts(first, last, columns)))
    order = {start: position for position, start in enumerate(starts)}
    shown = []

    def progress(start, results):
        followed = results[start][1]
        shown.append(results[start][0] if followed else np.nan)
        if on_update is not None and len(shown) % UPDATE_EVERY == 0:
            on_update(np.array(shown, float))

    results = _pair_results(path, starts, fps, should_stop, on_each=progress)
    done = [start for start in starts if start in results]
    stopped = len(done) < len(starts)

    # Pairs that were not followed: a cut, or chaotic footage?
    doubtful = [start for start in done if not results[start][1]]
    neighbor = {start: (start + 1 if start + 2 <= last else start - 1)
                for start in doubtful if last - first >= 2}
    neighbor_followed = {}
    if neighbor and not stopped:
        try:
            checked = _pair_results(path, sorted(set(neighbor.values())), fps, should_stop)
            neighbor_followed = {start: checked[other][1]
                                 for start, other in neighbor.items() if other in checked}
        except DecodeError:
            pass                        # no answer: they are treated as cuts

    values, rough = [], []
    for start in done:
        motion, followed = results[start]
        if followed:
            values.append(motion)
            rough.append(False)
        elif neighbor_followed.get(start) is False:
            values.append(motion)       # chaotic footage: the rough estimate
            rough.append(True)
        else:
            values.append(np.nan)       # a cut
            rough.append(False)
    return MotionData(frames=done, values=np.array(values, float),
                      rough=np.array(rough, bool))

# Takes the video and segment
# Calls motion_starts and _pair_results. Then it takes every pair marked "not followed" and checks the pair next to it.
# If the neighbor was followed, the first pair held a cut. If the neighbor was not followed either, the footage is chaotic.
# Hands off motion data with one entry per stripe

# Numbers that describe the motion of a segment.
@dataclass(frozen=True)
class MotionSummary:
    average: float         # % of width per second
    median: float
    peak: float
    peak_frame: int        # the busiest moment
    calmest: float
    calmest_frame: int
    measured: int          # stripes with a value
    skipped: int           # stripes left out because they fell on a cut
    rough: int = 0         # of the measured ones, how many are rough estimates


# Works out the average, median, busiest and calmest moment of the motion. Stripes with no value
# (NaN, the cuts) are left out, and it raises an error if there is no motion to summarize.
def summarize_motion(data):
    values = np.asarray(data.values, float)
    known = ~np.isnan(values)
    if not known.any():
        raise ValueError("There is no motion to summarize.")
    good = values[known]
    frames = np.asarray(data.frames)[known]
    return MotionSummary(
        average=float(good.mean()),
        median=float(np.median(good)),
        peak=float(good.max()),
        peak_frame=int(frames[good.argmax()]),
        calmest=float(good.min()),
        calmest_frame=int(frames[good.argmin()]),
        measured=int(known.sum()),
        skipped=int((~known).sum()),
        rough=int(data.rough_flags()[known].sum()),
    )


# Makes the colors of the motion strip: an (n x 3) uint8 array in B, G, R order. 0 is blue and
# `full` (MOTION_FULL) and above is red, with light blue, yellow and orange in between. Stripes with
# no value (NaN) are gray. Stripes marked in `rough` (an array of True/False) get the same colors,
# washed out.
def motion_colors(values, full=MOTION_FULL, rough=None):
    values = np.asarray(values, float).reshape(-1)
    unknown = np.isnan(values)
    share = np.clip(np.nan_to_num(values, nan=0.0) / full, 0.0, 1.0)
    position = share * (len(_STOPS) - 1)
    low = np.minimum(position.astype(int), len(_STOPS) - 2)
    mix = (position - low)[:, None]
    colors = _STOPS[low] * (1 - mix) + _STOPS[low + 1] * mix
    if rough is not None:
        washed = np.asarray(rough, bool).reshape(-1)
        colors[washed] = colors[washed] * (1 - ROUGH_WASH) + ROUGH_GRAY * ROUGH_WASH
    result = np.rint(colors).astype(np.uint8)
    result[unknown] = UNKNOWN_BGR
    return result.reshape(-1, 3)