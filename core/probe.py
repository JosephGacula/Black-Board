import json # Used to read the JSON text provided by ffprobe
import os # Used to check that a file can be run
import shutil # Used to look for ffprobe on the PATH
import subprocess # Used to launch ffprobe
import sys # Used to tell whether this is the packaged app, and where it keeps its files
from dataclasses import dataclass # Used to bring in a decorator that turns VideoInfo into a data class
from fractions import Fraction # Exact fractions, used to parse the frame rate
from typing import Optional # Lets optional fields be "None", such as profile


# On Windows this stops a black console window from flashing up when the
# packaged (windowed) app runs ffprobe. It does nothing on other systems.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# A Mac app that is opened by double-clicking does not get the folders that Homebrew installs
# programs into, so ffprobe is also looked for in these.
_EXTRA_FOLDERS = ("/opt/homebrew/bin", "/usr/local/bin")


# The folder that holds the files bundled into the packaged app, or None when running from source.
def _bundled_folder():
    if not getattr(sys, "frozen", False):
        return None
    return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))


# Finds the ffprobe program. A copy bundled with the packaged app comes first, so users do not
# have to install FFmpeg. Then it looks on the PATH, then in the folders above. If it is
# nowhere, it returns plain "ffprobe", so running it gives the usual "not found" error.
def find_ffprobe():
    folder = _bundled_folder()
    if folder:
        for name in ("ffprobe.exe", "ffprobe"):
            candidate = os.path.join(folder, name)
            if os.path.isfile(candidate):
                return candidate
    found = shutil.which("ffprobe")
    if found:
        return found
    for folder in _EXTRA_FOLDERS:
        candidate = os.path.join(folder, "ffprobe")
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return "ffprobe"

# How many seconds the audio and video lengths may differ and still count as
# "matching". Audio is stored in small chunks (an AAC chunk is about 23 ms),
# so a tiny gap is normal even in a perfectly good file.
AV_TOLERANCE = 0.2


@dataclass
class VideoInfo:
    # These fields are always present in a valid video
    codec: str                 # Example: "h264"
    width: int                 # Pixels
    height: int                # Pixels
    fps: float                 # Frames per second, example: 29.97 FPS
    duration: float            # Seconds
    has_audio: bool            # Does this video have audio or not?

    # ffprobe can sometimes leave these out, so they can be "None"
    profile: Optional[str] = None       # Example: "High"
    bitrate: Optional[int] = None       # Video stream, bits per second
    frame_count: Optional[int] = None   # Number of frames in the entire video
    pix_fmt: Optional[str] = None       # Example: "yuv420p"
    color_space: Optional[str] = None   # Example: "bt709"
    keyframe_count: Optional[int] = None   # Number of keyframes (I-frames)
    avg_gop: Optional[float] = None        # Average frames between keyframes
    max_gop: Optional[int] = None          # Longest gap between keyframes

    # Audio details (first audio track). When there is no audio (has_audio is False),
    # these are all None and audio_track_count is 0
    audio_codec: Optional[str] = None           # e.g. "aac"
    audio_sample_rate: Optional[int] = None     # samples per second, e.g. 48000
    audio_channels: Optional[int] = None        # 1 = mono, 2 = stereo
    audio_bitrate: Optional[int] = None         # bits per second
    audio_duration: Optional[float] = None      # seconds
    audio_track_count: int = 0                  # number of audio tracks

    # These properties use existing stored fields to calculate more fields

    # Uses already stored width and height to calculate video resolution
    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"

    # Subtracts video length from audio length to see if there's any difference.
    # Audio length minus video length, in seconds (None if unknown).
    @property
    def audio_length_diff(self) -> Optional[float]:
        if self.audio_duration is None or self.duration <= 0:
            return None
        return self.audio_duration - self.duration

    # Uses previous property to determine if audio matches the video.
    # True if the audio and video are about the same length.
    @property
    def audio_matches_video(self) -> Optional[bool]:
        diff = self.audio_length_diff
        return None if diff is None else abs(diff) <= AV_TOLERANCE


# Error for if a video file can't be read.
# Raised when a video can't be read.
class ProbeError(Exception):
    pass


# Runs ffprobe on a file with error handling
def run_ffprobe(path):
    cmd = [
        find_ffprobe(), "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(path),
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            creationflags=_NO_WINDOW,
        )
    except FileNotFoundError:
        raise ProbeError("ffprobe was not found on this computer.")

    if result.returncode != 0:
        raise ProbeError(f"Could not read this file as a video: {path}")

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        raise ProbeError("ffprobe returned output that could not be understood.")


# Convert ffprobe's string values like "2356052" to int, or None.
def _to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# Convert ffprobe's string values like "11.578233" to float, or None.
def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# Turns the frame rate fraction that ffprobe provides (frames over seconds) into a decimal FPS,
# for example "30000/1001" becomes 29.97. Some files give "0/0", so it tries both fields.
def _parse_fps(stream):
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            fps = float(Fraction(stream[key]))
        except (KeyError, ZeroDivisionError, ValueError):
            continue
        if fps > 0:
            return fps
    return 0.0


# This just finds the audio streams in ffprobe's list and returns a dictionary of details from the
# first one it finds as well as the track count. It picks out the audio details from ffprobe's
# list of streams.
# Returns a dict whose keys match the audio fields of VideoInfo, so probe() can pass it straight
# in with **audio_fields(streams). The details come from the first audio track;
# audio_track_count counts all of them.
def audio_fields(streams):
    tracks = [s for s in streams if s.get("codec_type") == "audio"]
    if not tracks:
        return {"audio_track_count": 0}

    first = tracks[0]
    return {
        "audio_codec": first.get("codec_name"),
        "audio_sample_rate": _to_int(first.get("sample_rate")),
        "audio_channels": _to_int(first.get("channels")),
        "audio_bitrate": _to_int(first.get("bit_rate")),
        "audio_duration": _to_float(first.get("duration")),
        "audio_track_count": len(tracks),
    }


# Counts keyframes and works out GOP length for one video stream. This runs ffprobe over one video
# stream and marks each keyframe. It returns the keyframe count, the average gap between keyframes,
# and the longest gap.
# If total_frames and progress are given, progress(fraction) is called now and then with a number
# from 0.0 to 1.0.
# Returns (keyframe_count, avg_gop, max_gop), or (None, None, None) if ffprobe can't report it.
def get_gop_info(path, stream_index, total_frames=None, progress=None):
    cmd = [
        find_ffprobe(), "-v", "quiet",
        "-select_streams", str(stream_index),
        "-show_entries", "packet=flags",
        "-of", "csv=p=0",
        str(path),
    ]

    keyframe_positions = []
    count = 0
    try:
        with subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace",
            creationflags=_NO_WINDOW,
        ) as proc:
            # ffprobe prints one line per frame, e.g. "K__" for a keyframe.
            # Reading line by line lets us report progress as it goes.
            for line in proc.stdout:
                if not line.strip():
                    continue
                if "K" in line:
                    keyframe_positions.append(count)
                count += 1
                if progress and total_frames and count % 100 == 0:
                    progress(min(count / total_frames, 1.0))
            returncode = proc.wait()
    except OSError:
        return None, None, None

    if returncode != 0 or not keyframe_positions:
        return None, None, None

    # GOP lengths: frames from one keyframe up to the next (and to the end)
    boundaries = keyframe_positions + [count]
    gop_lengths = [boundaries[i + 1] - boundaries[i]
                   for i in range(len(keyframe_positions))]

    avg_gop = sum(gop_lengths) / len(gop_lengths)
    return len(keyframe_positions), avg_gop, max(gop_lengths)


# This is the main probe function. It reads a video's properties: it runs ffprobe on the video,
# finds the duration, keyframes, etc. and puts it all into a VideoInfo object.
# progress is optional. If given, it is called with a number from 0 to 100 as the work proceeds,
# or with -1 if the amount of work isn't known.
def probe(path, progress=None):
    def report(percent):
        if progress is not None:
            progress(percent)

    report(0)
    data = run_ffprobe(path)
    streams = data.get("streams", [])

    # 1. Find the real video stream (skip embedded cover art)
    video = None
    for s in streams:
        is_video = s.get("codec_type") == "video"
        is_cover_art = s.get("disposition", {}).get("attached_pic", 0) == 1
        if is_video and not is_cover_art:
            video = s
            break
    if video is None:
        raise ProbeError("No video stream found in this file.")

    # 2. Is there an audio stream?
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    # 3. Duration: prefer the video stream, fall back to the container
    duration = _to_float(video.get("duration"))
    if duration is None:
        duration = _to_float(data.get("format", {}).get("duration"))
    if duration is None:
        duration = 0.0

    report(5)

    # 4. Keyframes and GOP length (the slow part)
    index = video.get("index", 0)
    total_frames = _to_int(video.get("nb_frames"))
    if total_frames:
        keyframes, avg_gop, max_gop = get_gop_info(
            path, index, total_frames,
            lambda fraction: report(5 + int(fraction * 94)),
        )
    else:
        report(-1)   # we don't know how much work there is: busy bar
        keyframes, avg_gop, max_gop = get_gop_info(path, index)

    # 5. Build the result
    try:
        info = VideoInfo(
            codec=video["codec_name"],
            width=video["width"],
            height=video["height"],
            fps=_parse_fps(video),
            duration=duration,
            has_audio=has_audio,
            profile=video.get("profile"),
            bitrate=_to_int(video.get("bit_rate")),
            frame_count=_to_int(video.get("nb_frames")),
            pix_fmt=video.get("pix_fmt"),
            color_space=video.get("color_space"),
            keyframe_count=keyframes,
            avg_gop=avg_gop,
            max_gop=max_gop,
            **audio_fields(streams),
        )
    except KeyError as e:
        raise ProbeError(f"The video stream is missing required data: {e}")

    report(100)
    return info # returns the video info fields to be displayed in the metadata card and the slider range