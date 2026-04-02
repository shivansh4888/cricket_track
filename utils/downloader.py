"""
utils/downloader.py — Download video from URL (YouTube via yt-dlp, direct MP4, etc.)
"""

import os
import re
import tempfile
import urllib.request
from pathlib import Path


def is_youtube_url(url: str) -> bool:
    patterns = [
        r"(https?://)?(www\.)?(youtube\.com/watch\?v=|youtu\.be/)",
        r"(https?://)?(www\.)?youtube\.com/shorts/",
    ]
    return any(re.search(p, url) for p in patterns)


def download_video(url: str, out_dir: str) -> str:
    """
    Download video from a public URL.
    - YouTube URLs → yt-dlp (best mp4 up to 720p)
    - Direct video links → urllib
    Returns local file path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / "input_video.mp4")

    if is_youtube_url(url):
        return _download_youtube(url, out_path)
    else:
        return _download_direct(url, out_path)


def _download_youtube(url: str, out_path: str) -> str:
    try:
        import yt_dlp
    except ImportError:
        raise RuntimeError("yt-dlp not installed. Run: pip install yt-dlp")

    # Priority order:
    #  1. H.264 video (avc1) + m4a audio, max 720p  ← OpenCV can always decode this
    #  2. Any mp4 up to 720p
    #  3. Absolute fallback (any format, then re-encoded by ffmpeg)
    #
    # We explicitly EXCLUDE AV1 (av01) and VP9 (vp9) because OpenCV / libav
    # on most servers does NOT have hardware AV1 decoding and will fail.
    FORMAT = (
        "bestvideo[vcodec^=avc1][height<=720][ext=mp4]+bestaudio[ext=m4a]"
        "/bestvideo[vcodec^=avc1][height<=720]+bestaudio"
        "/bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]"
        "/best[height<=720][ext=mp4]"
        "/best[height<=720]"
        "/best"
    )

    ydl_opts = {
        "format": FORMAT,
        "outtmpl": out_path,
        "merge_output_format": "mp4",
        # Post-process with ffmpeg to guarantee H.264 output
        "postprocessors": [{
            "key": "FFmpegVideoConvertor",
            "preferedformat": "mp4",
        }],
        # Force re-encode to H.264 if the downloaded codec is not H.264
        "postprocessor_args": {
            "ffmpeg": ["-vcodec", "libx264", "-preset", "fast", "-crf", "23",
                       "-acodec", "aac", "-movflags", "+faststart"],
        },
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "retries": 3,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # yt-dlp may append extension — find the actual file
    if not os.path.exists(out_path):
        candidates = sorted(
            Path(out_path).parent.glob("input_video*"),
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if candidates:
            return str(candidates[0])
        raise FileNotFoundError("yt-dlp download failed — no output file found.")

    return out_path


def _download_direct(url: str, out_path: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; CricketTracker/1.0)"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp, open(out_path, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)  # 1 MB chunks
            if not chunk:
                break
            f.write(chunk)

    if os.path.getsize(out_path) == 0:
        raise RuntimeError(f"Downloaded file is empty: {url}")

    return out_path
