# Black Board

Black Board is a local desktop app that probes, decodes, and analyzes your video files so that cinematic concepts can be translated into understandable metrics without the hassle of importing individual clips. Open a clip and Black Board shows you what it is made of: the technical details, the brightness and color of any frame, and how the colors, movement and shots change over a stretch of the video.

Built with Python, PySide6, OpenCV, NumPy and FFmpeg. It runs on Windows and macOS.

![Black Board main window](screenshot.png)

## What it does

Black Board works through your video files in three stages: it probes, decodes, analyzes frame information:

1. **Probe** (`probe.py`): `ffprobe` reads the file's properties.
2. **Decode** (`decode.py`): OpenCV reads the frames, one at a time or only the ones that are asked for.
3. **Analyze** (`analyze.py`): measurements taken from a single frame, as plain arrays. Metrics for both frames and segments are derived from here.

- **Metadata Report:** The metadata section lists technical properties such as codec, frame rate, resolution, and bitrate. Audio properties are also listed.
- **Browsing Frame by Frame:** Use a simple visual preview interface to decode your video and select specific frames or segments for further analysis.
- **Frame Analysis:** See measured quantities for brightness, contrast, color and more instantly reported for your selected frame.
- **Graphical Views:** View standard visual depictions of frame information such as a luminance histogram, waveform, color palette, and vectorscope.
- **Segment Analysis:** See color, brightness, and motion visualized through barcodes for your selected segments.
- **Shot Detection:** Break down your video into detected straight cuts and measure its pace.

Hover over any label or view in the app for a short plain-language explanation of what the tool or measurement means. Click or drag on a strip to jump to that moment in the video.

## Download

1. Download `Black-Board-Windows.zip` from the [latest release](https://github.com/JosephGacula/Black-Board/releases/latest).
2. Unzip it and run `Black Board.exe`.

Windows may show a SmartScreen warning because the app isn't signed. Click More info, then Run anyway.

Black Board includes ffprobe from [FFmpeg](https://ffmpeg.org), licensed under the GPL. The license text is in `FFmpeg-LICENSE.txt` in the download, and the source is available from [ffmpeg.org](https://ffmpeg.org/download.html).