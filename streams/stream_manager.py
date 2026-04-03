"""
streams/stream_manager.py

Handles YouTube live stream URL extraction and OpenCV capture.
Supports auto-reconnect and multiple concurrent streams.
"""

import cv2
import time
import subprocess
import threading
import logging
from collections import deque
from typing import Optional, Callable

import config

logger = logging.getLogger(__name__)


def get_stream_url(youtube_url: str) -> Optional[str]:
    """
    Use yt-dlp to extract a direct video stream URL from a YouTube link.
    Returns the best available stream URL, or None on failure.
    """
    try:
        result = subprocess.run(
            [
                "yt-dlp",
                "--get-url",
                "-f", "best[ext=mp4]/best",
                "--no-playlist",
                youtube_url,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        url = result.stdout.strip()
        if url:
            logger.info(f"Resolved stream URL for {youtube_url}")
            return url
        logger.error(f"yt-dlp returned no URL for {youtube_url}: {result.stderr}")
    except subprocess.TimeoutExpired:
        logger.error(f"yt-dlp timed out for {youtube_url}")
    except FileNotFoundError:
        logger.error("yt-dlp not found. Install with: pip install yt-dlp")
    except Exception as e:
        logger.error(f"yt-dlp error for {youtube_url}: {e}")
    return None


class StreamReader:
    """
    Wraps an OpenCV VideoCapture with auto-reconnect logic.

    Runs a background thread that continuously reads frames into a
    rolling deque buffer.  The consumer calls read_frame() to get
    the latest frame without blocking on network I/O.
    """

    def __init__(
        self,
        youtube_url: str,
        frame_buffer_size: int = config.FRAME_BUFFER_SIZE,
        on_event: Optional[Callable] = None,
    ):
        self.youtube_url = youtube_url
        self.frame_buffer: deque = deque(maxlen=frame_buffer_size)
        self.on_event = on_event          # Optional callback for external use

        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._retry_count = 0

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def start(self) -> bool:
        """Open the stream and start the background reader thread."""
        if not self._connect():
            return False
        self._running = True
        self._thread = threading.Thread(
            target=self._read_loop, daemon=True, name=f"reader-{id(self)}"
        )
        self._thread.start()
        logger.info(f"StreamReader started for {self.youtube_url}")
        return True

    def stop(self):
        """Signal the reader thread to stop and release resources."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        self._release()
        logger.info(f"StreamReader stopped for {self.youtube_url}")

    def read_frame(self):
        """
        Return (timestamp, frame) of the most recent frame, or None.
        Non-blocking – safe to call from the main processing thread.
        """
        with self._lock:
            if self.frame_buffer:
                return self.frame_buffer[-1]
        return None

    def get_buffer_snapshot(self):
        """Return a copy of the full frame buffer (for clip saving)."""
        with self._lock:
            return list(self.frame_buffer)

    def is_alive(self) -> bool:
        return self._running and (self._thread is not None) and self._thread.is_alive()

    # ──────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────

    def _connect(self) -> bool:
        """Resolve the YouTube URL and open an OpenCV capture."""
        direct_url = get_stream_url(self.youtube_url)
        if not direct_url:
            return False

        cap = cv2.VideoCapture(direct_url)
        if not cap.isOpened():
            logger.error(f"OpenCV could not open stream: {direct_url[:80]}")
            cap.release()
            return False

        self._release()          # Close any previous capture
        self._cap = cap
        self._retry_count = 0
        logger.info(f"OpenCV capture opened: {self.youtube_url}")
        return True

    def _release(self):
        if self._cap:
            self._cap.release()
            self._cap = None

    def _read_loop(self):
        """Background thread: continuously read frames, reconnect on failure."""
        consecutive_failures = 0

        while self._running:
            if self._cap is None:
                time.sleep(config.STREAM_RECONNECT_DELAY)
                self._reconnect()
                continue

            ret, frame = self._cap.read()

            if not ret or frame is None:
                consecutive_failures += 1
                logger.warning(
                    f"Frame read failed ({consecutive_failures}) for {self.youtube_url}"
                )
                if consecutive_failures >= 10:
                    logger.error("Too many read failures – reconnecting")
                    consecutive_failures = 0
                    self._reconnect()
                time.sleep(0.1)
                continue

            consecutive_failures = 0
            timestamp = time.time()

            with self._lock:
                self.frame_buffer.append((timestamp, frame))

    def _reconnect(self):
        """Attempt to re-open the stream, up to MAX_RETRIES times."""
        self._release()

        if self._retry_count >= config.STREAM_MAX_RETRIES:
            logger.error(
                f"Max retries ({config.STREAM_MAX_RETRIES}) reached for "
                f"{self.youtube_url}. Stream disabled."
            )
            self._running = False
            return

        self._retry_count += 1
        delay = config.STREAM_RECONNECT_DELAY * self._retry_count
        logger.info(
            f"Reconnect attempt {self._retry_count}/{config.STREAM_MAX_RETRIES} "
            f"for {self.youtube_url} in {delay}s"
        )
        time.sleep(delay)
        self._connect()


class StreamManager:
    """
    Manages a pool of StreamReader instances, one per configured URL.
    """

    def __init__(self, urls: list = None):
        self.urls = urls or config.STREAMS
        self.readers: dict[str, StreamReader] = {}

    def start_all(self):
        for url in self.urls:
            reader = StreamReader(url)
            if reader.start():
                self.readers[url] = reader
            else:
                logger.error(f"Failed to start stream: {url}")

    def stop_all(self):
        for reader in self.readers.values():
            reader.stop()
        self.readers.clear()

    def get_active_readers(self) -> list[StreamReader]:
        return [r for r in self.readers.values() if r.is_alive()]

    def health_check(self):
        """Restart any dead streams."""
        for url, reader in list(self.readers.items()):
            if not reader.is_alive():
                logger.warning(f"Dead stream detected: {url}. Restarting…")
                reader.stop()
                new_reader = StreamReader(url)
                if new_reader.start():
                    self.readers[url] = new_reader
