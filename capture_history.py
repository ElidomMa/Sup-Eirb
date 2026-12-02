"""Enregistrement asynchrone des captures originales."""

from datetime import datetime
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
import time

import cv2


CAPTURES_ROOT = Path(__file__).resolve().parent / "artifacts" / "captures"


class CaptureRecorder:
    def __init__(self, root=CAPTURES_ROOT, queue_size=4):
        self.root = Path(root)
        self.queue = Queue(maxsize=queue_size)
        self.session = None
        self.error = None
        self.dropped = 0
        self.interval = 1.0
        self.next_capture = 0.0
        self.index = 0
        self.stopping = Event()
        self.worker = Thread(target=self._write, name="capture-writer", daemon=False)
        self.worker.start()

    def start(self):
        self.stop()
        self.session = self.root / datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_%f")
        self.error = None
        self.dropped = self.index = 0
        self.next_capture = 0.0

    def stop(self):
        self.session = None

    def offer(self, image, now=None):
        now = time.perf_counter() if now is None else now
        if self.session is None or self.stopping.is_set() or now < self.next_capture:
            return
        self.next_capture = now + self.interval
        if self.queue.full():
            self.dropped += 1
            return
        self.index += 1
        path = self.session / f"{self.index:08d}.png"
        try:
            self.queue.put_nowait((path, image.copy()))
        except Full:
            self.dropped += 1

    def _write(self):
        while not self.stopping.is_set() or not self.queue.empty():
            try:
                path, image = self.queue.get(timeout=0.05)
            except Empty:
                continue
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), image):
                    raise OSError(f"Écriture impossible : {path}")
            except Exception as exc:
                self.error = str(exc)
            finally:
                self.queue.task_done()

    def close(self):
        self.stop()
        self.stopping.set()

    def sessions(self):
        if not self.root.exists():
            return []
        return sorted((p for p in self.root.iterdir() if p.is_dir()), reverse=True)
