"""Sources de capture du jeu et worker de capture.

* X11 : fenêtre cliente détectée automatiquement, lue par XComposite + XShm
  (``desktop.x11.WindowCapturer``) ; seule la fenêtre du jeu est lue.
* Wayland : XDG Desktop Portal (ScreenCast) + PipeWire.  Wayland interdit à
  une application de lire une autre fenêtre sans accord : le portail affiche
  une fois le sélecteur système, puis le jeton de restauration est réutilisé.
  Si le jeu tourne sous XWayland (cas par défaut des jeux SDL lancés par
  Sup-Eirb), la capture X11 est utilisée directement.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np


class SourceClosed(RuntimeError):
    """La fenêtre ou le flux du jeu n'existe plus."""


def session_type() -> str:
    kind = os.environ.get("XDG_SESSION_TYPE", "").lower()
    if kind in ("x11", "wayland"):
        return kind
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    return "x11" if os.environ.get("DISPLAY") else "unknown"


@dataclass
class Frame:
    image: np.ndarray
    index: int
    captured_at: float  # time.perf_counter()
    wall_time: float  # time.time()
    capture_ms: float


class LatestSlot:
    """File bornée à un élément : la nouvelle valeur remplace l'ancienne."""

    def __init__(self):
        self._value = None
        self._condition = threading.Condition()
        self.replaced = 0

    def put(self, value) -> None:
        with self._condition:
            if self._value is not None:
                self.replaced += 1
            self._value = value
            self._condition.notify_all()

    def take(self, timeout: float | None = None):
        with self._condition:
            if self._value is None and timeout:
                self._condition.wait(timeout)
            value, self._value = self._value, None
            return value

    def peek(self):
        return self._value

    def wake(self):
        with self._condition:
            self._condition.notify_all()


class X11Source:
    name = "X11 XComposite"

    def __init__(self, xid: int):
        self.xid = xid
        self.capturer = None

    def grab(self):
        from desktop.x11 import WindowCapturer, X11Error
        if self.capturer is None:  # créé dans le thread de capture
            self.capturer = WindowCapturer(self.xid)
        try:
            return self.capturer.grab()
        except X11Error as exc:
            raise SourceClosed(str(exc)) from exc

    def close(self):
        if self.capturer is not None:
            self.capturer.close()
            self.capturer = None


class PortalSource:
    """Capture Wayland par XDG Desktop Portal ScreenCast et GStreamer ``pipewiresrc``."""

    name = "Wayland PipeWire"
    TOKEN_FILE = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) \
        / "sup-eirb" / "portal.json"

    def __init__(self, max_size=(1920, 1080)):
        self.max_size = max_size
        self.process = None
        self.connection = None
        self.size = None
        self._latest = None
        self._reader = None
        self._closed = False

    # -- D-Bus --------------------------------------------------------------
    def _request(self, method, signature, args, token):
        from jeepney import DBusAddress, MatchRule, new_method_call
        from jeepney.bus_messages import message_bus
        portal = DBusAddress("/org/freedesktop/portal/desktop", "org.freedesktop.portal.Desktop",
                             "org.freedesktop.portal.ScreenCast")
        sender = self.connection.unique_name[1:].replace(".", "_")
        path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
        rule = MatchRule(type="signal", interface="org.freedesktop.portal.Request",
                         member="Response", path=path)
        self.connection.send_and_get_reply(message_bus.AddMatch(rule))
        with self.connection.filter(rule) as queue:
            reply = self.connection.send_and_get_reply(
                new_method_call(portal, method, signature, args))
            if reply.header.message_type.name == "error":
                raise SourceClosed(f"Portail : {reply.body}")
            response = self.connection.recv_until_filtered(queue, timeout=300)
        code, results = response.body
        if code != 0:
            raise SourceClosed("Partage d'écran refusé ou annulé dans le portail.")
        return results

    def start(self):
        from jeepney import DBusAddress, new_method_call
        from jeepney.io.blocking import open_dbus_connection
        if not self._gst_available():
            raise SourceClosed("GStreamer pipewiresrc introuvable (gstreamer1.0-pipewire).")
        self.connection = open_dbus_connection(bus="SESSION", enable_fds=True)
        stamp = str(int(time.time() * 1000))
        results = self._request("CreateSession", "a{sv}", (
            {"handle_token": ("s", "c" + stamp), "session_handle_token": ("s", "s" + stamp)},),
            "c" + stamp)
        session = results["session_handle"][1]
        options = {"handle_token": ("s", "o" + stamp), "types": ("u", 2),  # fenêtre
                   "multiple": ("b", False), "cursor_mode": ("u", 1), "persist_mode": ("u", 2)}
        token = self._restore_token()
        if token:
            options["restore_token"] = ("s", token)
        self._request("SelectSources", "oa{sv}", (session, options), "o" + stamp)
        started = self._request("Start", "osa{sv}", (session, "", {"handle_token": ("s", "t" + stamp)}),
                                "t" + stamp)
        if "restore_token" in started:
            self._save_token(started["restore_token"][1])
        node, properties = started["streams"][1][0]
        width, height = properties.get("size", ("(ii)", (1280, 720)))[1]
        portal = DBusAddress("/org/freedesktop/portal/desktop", "org.freedesktop.portal.Desktop",
                             "org.freedesktop.portal.ScreenCast")
        reply = self.connection.send_and_get_reply(
            new_method_call(portal, "OpenPipeWireRemote", "oa{sv}", (session, {})))
        fd = reply.body[0].to_raw_fd()
        scale = min(1.0, self.max_size[0] / width, self.max_size[1] / height)
        self.size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
        command = ["gst-launch-1.0", "-q", "pipewiresrc", f"fd={fd}", f"path={node}",
                   "always-copy=true", "!", "videoconvert", "!", "videoscale", "!",
                   f"video/x-raw,format=BGR,width={self.size[0]},height={self.size[1]}", "!",
                   "fdsink", "fd=1", "sync=false"]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        pass_fds=(fd,), bufsize=0)
        os.close(fd)
        self._reader = threading.Thread(target=self._read, name="portal-reader", daemon=True)
        self._reader.start()

    @staticmethod
    def _gst_available() -> bool:
        try:
            return subprocess.run(["gst-inspect-1.0", "pipewiresrc"], capture_output=True,
                                  timeout=5).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def _restore_token(self):
        try:
            return json.loads(self.TOKEN_FILE.read_text()).get("restore_token")
        except (OSError, ValueError):
            return None

    def _save_token(self, token):
        self.TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        self.TOKEN_FILE.write_text(json.dumps({"restore_token": token}))

    def _read(self):
        width, height = self.size
        size = width * height * 3
        stream = self.process.stdout
        while not self._closed:
            buffer = bytearray(size)
            view, filled = memoryview(buffer), 0
            while filled < size:
                count = stream.readinto(view[filled:])
                if not count:
                    self._closed = True
                    return
                filled += count
            self._latest = np.frombuffer(buffer, np.uint8).reshape(height, width, 3)

    def grab(self):
        if self.process is None:
            self.start()
        if self._closed or self.process.poll() is not None:
            raise SourceClosed("Le flux PipeWire du jeu s'est arrêté.")
        image, self._latest = self._latest, None
        return image

    def close(self):
        self._closed = True
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(2)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.connection is not None:
            self.connection.close()
            self.connection = None


class CaptureWorker(threading.Thread):
    """Lit la source à une fréquence bornée et publie uniquement la dernière image."""

    def __init__(self, source, outputs: list[LatestSlot], fps: float = 60.0, on_closed=None,
                 on_frame=None):
        super().__init__(name="capture", daemon=True)
        self.source = source
        self.outputs = outputs
        self.interval = 1.0 / fps
        self.on_closed = on_closed
        self.on_frame = on_frame
        self.stop_event = threading.Event()
        self.index = 0
        self.error = None
        self.last_ms = 0.0
        self._times: list[float] = []
        self.blank = 0

    def set_fps(self, fps: float):
        self.interval = 1.0 / max(1.0, fps)

    @property
    def fps(self) -> float:
        times = self._times
        if len(times) < 2 or time.perf_counter() - times[-1] > 1.0:
            return 0.0
        return (len(times) - 1) / (times[-1] - times[0])

    def run(self):
        next_tick = time.perf_counter()
        try:
            while not self.stop_event.is_set():
                started = time.perf_counter()
                image = self.source.grab()
                finished = time.perf_counter()
                if image is not None:
                    self.index += 1
                    self.last_ms = (finished - started) * 1000
                    frame = Frame(image, self.index, finished, time.time(), self.last_ms)
                    for output in self.outputs:
                        output.put(frame)
                    if self.on_frame is not None:
                        self.on_frame(frame)
                    self._times = (self._times + [finished])[-30:]
                else:
                    self.blank += 1  # fenêtre réduite ou en cours de redimensionnement
                next_tick = max(next_tick + self.interval, time.perf_counter())
                self.stop_event.wait(max(0.0, next_tick - time.perf_counter()))
        except SourceClosed as exc:
            self.error = str(exc)
            if self.on_closed is not None:
                self.on_closed(str(exc))
        except Exception as exc:  # pragma: no cover - remonté à l'interface
            import logging
            logging.getLogger("sup-eirb.capture").exception("capture")
            self.error = f"Capture interrompue : {exc!r}"
            if self.on_closed is not None:
                self.on_closed(self.error)
        finally:
            self.source.close()

    def stop(self, timeout: float = 2.0):
        self.stop_event.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)
