"""Record the pygame window to speed<speed>.mp4. Messages go to the terminal only.

Encoding runs in a background thread with a fast x264 preset, so the drive loop
only has to copy the picture.
"""
import queue
import threading
from pathlib import Path


class Recorder:
    def __init__(self, fps):
        self.fps, self.writer, self.path, self.frames = fps, None, None, 0

    def start(self, size, speed):
        if self.writer is not None:
            print(f"Already recording: {self.path.name}")
            return
        try:
            import imageio_ffmpeg
        except ImportError:
            print("Cannot record. Install first:  pip install imageio-ffmpeg")
            return
        name, number = f"speed{speed:.0f}", 2
        path = Path.cwd() / f"{name}.mp4"
        while path.exists():                  # never overwrite an earlier video
            path = Path.cwd() / f"{name}_{number}.mp4"
            number += 1
        self.writer = imageio_ffmpeg.write_frames(
            str(path), size, fps=self.fps, macro_block_size=2,
            output_params=["-preset", "ultrafast", "-threads", "2"])
        self.writer.send(None)
        self.path, self.frames, self.error = path, 0, None
        # bounded: if the encoder is too slow the drive waits, no frame is lost
        self.queue = queue.Queue(maxsize=40)
        self.thread = threading.Thread(target=self._encode, daemon=True)
        self.thread.start()
        print(f"Recording started: {path.name}  (press O to save)")

    def _encode(self):
        while True:
            data = self.queue.get()
            if data is None:
                return
            if self.error is None:            # after an error, only empty the queue
                try:
                    self.writer.send(data)
                    self.frames += 1
                except Exception as error:
                    self.error = error
                    print(f"Recording failed: {error}")

    def add(self, rgb_bytes):
        if self.writer is not None:
            self.queue.put(rgb_bytes)

    def save(self):
        if self.writer is None:
            return
        self.queue.put(None)                  # encode what is left, then stop
        self.thread.join()
        self.writer.close()
        self.writer = None
        print(f"Video saved: {self.path}  ({self.frames / self.fps:.1f} s)")