# The color barcode turns a stretch of the video into one strip of color.
#
# The chosen segment is sampled at evenly spaced moments. Each moment becomes one stripe, which is
# just the average color of that frame. Lined up side by side from the start of the segment to the
# end, the stripes show how the colors and brightness change over time.

import numpy as np

from blackboard.analyze import LUMA_B, LUMA_G, LUMA_R, average_color
from blackboard.decode import DecodeError, read_frames

# How many stripes a barcode has (fewer for a segment with fewer frames)
BARCODE_COLUMNS = 400

# The progress callback is called after every this many stripes
UPDATE_EVERY = 10


# Counts how many frames are in the segment first..last, with both ends included.
# Raises an error if the numbers don't make sense (negative, or the end before the start).
def segment_length(first, last):
    if first < 0:
        raise ValueError("Frame numbers must not be negative.")
    if last < first:
        raise ValueError("The segment end must not be before its start.")
    return last - first + 1


# Works out how many stripes the barcode will have. Normally that is columns (400), but a short
# segment with fewer frames than that just gets one stripe per frame.
def barcode_columns(first, last, columns=BARCODE_COLUMNS):
    length = segment_length(first, last)
    if columns < 1:
        raise ValueError("A barcode needs at least one stripe.")
    return min(columns, length)


# Picks which frames to measure. The segment is cut into equal slices, one per stripe, and the
# frame in the middle of each slice is the one used. Returns a list of frame numbers.
def sample_indices(first, last, columns=BARCODE_COLUMNS):
    length = segment_length(first, last)
    count = barcode_columns(first, last, columns)
    return [first + int((slot + 0.5) * length / count) for slot in range(count)]


# Does the actual work: reads the sampled frames and gets the average color of each one
# (average_color) to make the stripes. Returns an array with one (blue, green, red) row per
# stripe, in order.
# on_update(colors_so_far) gets called every few stripes (UPDATE_EVERY) so the window can fill in
# as it goes, and should_stop() is checked after every stripe. If it says True, it stops and
# gives back what it has so far.
# Some videos say they have more frames than they really do. If frames can't be read partway
# through, it returns the stripes it already measured, and only raises DecodeError if it
# couldn't measure a single stripe.
def build_barcode(path, first, last, columns=BARCODE_COLUMNS,
                  on_update=None, should_stop=None):
    indices = sample_indices(first, last, columns)
    colors = []
    try:
        for frame in read_frames(path, indices):
            colors.append(average_color(frame.image))
            if on_update is not None and len(colors) % UPDATE_EVERY == 0:
                on_update(np.array(colors, np.uint8))
            if should_stop is not None and should_stop():
                break
    except DecodeError:
        if not colors:
            raise
    return np.array(colors, np.uint8).reshape(-1, 3)


# Makes the brightness barcode: the same stripes, but in gray. Each stripe becomes the gray that
# matches the brightness of its color (black for dark, white for bright), using the same weights
# as the brightness measurement (LUMA_B, LUMA_G, LUMA_R).
# No frames are read again, because the average brightness of the pixels is the same as the
# brightness of their average color.
# Returns an (n x 3) array where blue, green and red are equal.
def brightness_colors(colors):
    colors = np.asarray(colors, np.float64).reshape(-1, 3)
    level = colors @ np.array([LUMA_B, LUMA_G, LUMA_R])
    gray = np.clip(np.rint(level), 0, 255).astype(np.uint8)
    return np.repeat(gray[:, None], 3, axis=1)