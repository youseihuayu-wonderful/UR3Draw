#!/usr/bin/env python3
"""Loopback live viewer; only the main thread owns the UR3 simulation."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
import queue
import signal
import sys
import threading
import time
import traceback
from types import MappingProxyType
from typing import Mapping, Protocol
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from camera_targets import TARGET_NAMES
from ur3_sim_runtime import UR3Simulation


class Simulation(Protocol):
    def command(self, action: str) -> None: ...
    def tick(self) -> bool: ...
    def state(self) -> dict[str, object]: ...
    def render(self) -> dict[str, np.ndarray]: ...
    def close(self) -> None: ...


VIEWS = ("overview", "wrist", "ink")
ACTIONS = frozenset(("start", "pause", "resume", "reset"))
CONTROL_INTERVAL = 1.0 / 20.0
RENDER_INTERVAL = 1.0 / 10.0


@dataclass(frozen=True, slots=True)
class Snapshot:
    revision: int
    frame_revision: int
    state_json: bytes
    event: bytes
    frames: Mapping[str, bytes]


class Publications:
    """Share encoded immutable data, never a simulation or NumPy array."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.closing = threading.Event()
        self.stop_requested = False
        self.requested_speed = 1.0
        self.current: Snapshot | None = None

    def publish(self, state: dict[str, object], frames: dict[str, bytes] | None = None) -> None:
        state_json = json.dumps(
            {**state, "requested_speed": self.requested_speed},
            ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
        with self.condition:
            old = self.current
            changed = old is None or old.state_json != state_json
            if not changed and frames is None:
                return
            revision = (old.revision if old else 0) + int(changed)
            frame_revision = (old.frame_revision if old else 0) + int(frames is not None)
            immutable_frames = (
                MappingProxyType(frames) if frames is not None
                else old.frames if old else MappingProxyType({})
            )
            event = (
                b"id: " + str(revision).encode("ascii") + b"\nevent: state\ndata: "
                + state_json + b"\n\n"
                if changed else old.event
            )
            self.current = Snapshot(revision, frame_revision, state_json, event, immutable_frames)
            self.condition.notify_all()

    def snapshot(self) -> Snapshot:
        with self.condition:
            if self.current is None:
                raise RuntimeError("No initial simulation frame has been published")
            return self.current

    def changed(self, revision: int, *, frames: bool = False) -> Snapshot | None:
        def is_changed() -> bool:
            current = self.current
            return self.closing.is_set() or (
                current is not None
                and (current.frame_revision if frames else current.revision) != revision
            )

        with self.condition:
            if not self.condition.wait_for(is_changed, timeout=5.0) or self.closing.is_set():
                return None
            return self.current

    def close(self) -> None:
        with self.condition:
            self.closing.set()
            self.condition.notify_all()


class ViewerServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port: int, publications: Publications, commands: queue.Queue[str], html: bytes):
        self.publications = publications
        self.commands = commands
        self.html = html
        self.serving = threading.Event()
        super().__init__(("127.0.0.1", port), ViewerHandler)

    def service_actions(self) -> None:
        self.serving.set()


class ViewerHandler(BaseHTTPRequestHandler):
    server: ViewerServer
    protocol_version = "HTTP/1.1"
    server_version = "UR3Live/1.0"
    sys_version = ""

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(15.0)

    def log_message(self, format: str, *args: object) -> None:
        # Streaming connections are normal, not a per-frame access log.
        if len(args) >= 2 and str(args[1]).startswith(("4", "5")):
            super().log_message(format, *args)

    def _headers(self, status: int, content_type: str, length: int | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        if length is not None:
            self.send_header("Content-Length", str(length))
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()

    def _reply(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8") -> None:
        self._headers(status, content_type, len(body))
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        # Close after rejected requests so an unread request body cannot be reused.
        self.close_connection = True
        self._reply(status, json.dumps({"error": message}, ensure_ascii=False).encode("utf-8"))

    def _local_request(self) -> bool:
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self._error(403, "Only local viewer addresses are accepted")
            return False
        return True

    def do_GET(self) -> None:
        try:
            self._get()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            self.close_connection = True

    def _get(self) -> None:
        if not self._local_request():
            return
        path = urlsplit(self.path).path
        if path == "/":
            self._reply(200, self.server.html, "text/html; charset=utf-8")
        elif path == "/api/state":
            self._reply(200, self.server.publications.snapshot().state_json)
        elif path == "/events":
            self._events()
        elif path == "/favicon.ico":
            self._reply(204, b"", "image/x-icon")
        elif path in tuple(f"/frame/{view}.jpg" for view in VIEWS):
            view = path.rsplit("/", 1)[1].removesuffix(".jpg")
            self._reply(200, self.server.publications.snapshot().frames[view], "image/jpeg")
        elif path in tuple(f"/stream/{view}" for view in VIEWS):
            view = path.rsplit("/", 1)[1]
            self._mjpeg(view)
        else:
            self._error(404, "Unknown endpoint")

    def _events(self) -> None:
        self._headers(200, "text/event-stream; charset=utf-8")
        self.wfile.write(b"retry: 1500\n\n")
        revision = -1
        publications = self.server.publications
        while not publications.closing.is_set():
            snapshot = publications.changed(revision)
            if publications.closing.is_set():
                break
            if snapshot is None:
                self.wfile.write(b"event: heartbeat\ndata: {}\n\n")
            else:
                self.wfile.write(snapshot.event)
                revision = snapshot.revision
            self.wfile.flush()

    def _mjpeg(self, view: str) -> None:
        self._headers(200, "multipart/x-mixed-replace; boundary=ur3frame")
        part = b"--ur3frame\r\nContent-Type: image/jpeg\r\n\r\n"
        self.wfile.write(part)
        revision = -1
        publications = self.server.publications
        while not publications.closing.is_set():
            snapshot = publications.changed(revision, frames=True)
            if snapshot is None:
                continue
            self.wfile.write(snapshot.frames[view])
            # Chromium/WebKit commit a JPEG after the NEXT part's full header,
            # not just its boundary. Delimit by MIME boundary, without a future
            # frame's unknown length, so ready/paused frames display immediately.
            self.wfile.write(b"\r\n" + part)
            self.wfile.flush()
            revision = snapshot.frame_revision

    def do_POST(self) -> None:
        try:
            self._post()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            self.close_connection = True

    def _post(self) -> None:
        if not self._local_request():
            return
        if urlsplit(self.path).path != "/api/control":
            self._error(404, "Unknown endpoint")
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers.get('Host')}":
            self._error(403, "Cross-origin control requests are not accepted")
            return
        if self.headers.get("Transfer-Encoding") is not None:
            self._error(400, "Control requests must use Content-Length")
            return
        if self.headers.get_content_type() != "application/json":
            self._error(415, "Use application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._error(400, "Invalid Content-Length")
            return
        if not 0 < length <= 4096:
            self._error(413 if length > 4096 else 400, "Invalid control request size")
            return
        try:
            body = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError):
            self._error(400, "Control request is not valid JSON")
            return
        action = body.get("action") if isinstance(body, dict) else None
        if not isinstance(action, str) or action not in ACTIONS:
            self._error(400, "action must be start / pause / resume / reset")
            return
        if self.server.publications.closing.is_set():
            self._error(503, "The viewer is shutting down")
            return
        try:
            self.server.commands.put_nowait(action)
        except queue.Full:
            self._error(429, "The control queue is full; try again later")
            return
        self._reply(202, json.dumps({"queued": action}).encode("utf-8"))


def encode_frames(simulation: Simulation) -> dict[str, bytes]:
    rendered = simulation.render()
    frames: dict[str, bytes] = {}
    for view in VIEWS:
        with BytesIO() as buffer:
            image = Image.fromarray(rendered[view])
            try:
                image.save(buffer, format="JPEG", quality=88)
                frames[view] = buffer.getvalue()
            finally:
                image.close()
    return frames


def run_loop(simulation: Simulation, publications: Publications, commands: queue.Queue[str]) -> None:
    state = simulation.state()
    dirty = False
    fault: str | None = None
    next_tick = time.monotonic()
    next_render = next_tick
    control_interval = CONTROL_INTERVAL / publications.requested_speed

    def publish_error(exc: Exception) -> None:
        nonlocal state, fault, dirty
        traceback.print_exc(file=sys.stderr)
        fault = f"{type(exc).__name__}: {exc}"
        try:
            state = simulation.state()
        except Exception:
            # Preserve the last actual values if the runtime cannot provide new ones.
            pass
        state = {**state, "status": "error", "error": fault}
        dirty = False
        publications.publish(state)

    while not publications.stop_requested and not publications.closing.is_set():
        now = time.monotonic()
        deadlines = [now + 0.25]
        if state["status"] == "running" and fault is None:
            deadlines.append(next_tick)
        if dirty:
            deadlines.append(next_render)
        try:
            action = commands.get(timeout=max(0.0, min(deadlines) - now))
        except queue.Empty:
            action = None
        # Bound command work so an active producer cannot starve physics or rendering.
        for _ in range(32):
            if action is None:
                break
            try:
                if fault is not None and action not in ("start", "reset"):
                    raise RuntimeError("Simulation fault: reset or start a new run")
                simulation.command(action)
                state = simulation.state()
                if action in ("start", "resume"):
                    next_tick = time.monotonic()
                if action in ("start", "reset"):
                    fault = None
                    frames = encode_frames(simulation)
                    publications.publish(state, frames)
                    dirty = False
                    next_render = time.monotonic() + RENDER_INTERVAL
                else:
                    publications.publish(state)
            except Exception as exc:
                publish_error(exc)
            finally:
                commands.task_done()
            try:
                action = commands.get_nowait() if _ < 31 else None
            except queue.Empty:
                action = None
        if state["status"] == "running" and fault is None and time.monotonic() >= next_tick:
            tick_started = time.monotonic()
            try:
                dirty = simulation.tick() or dirty
                state = simulation.state()
                publications.publish(state)
            except Exception as exc:
                publish_error(exc)
            # Never skip trajectory rows or execute a backlog of catch-up ticks.
            next_tick = tick_started + control_interval
        if dirty and time.monotonic() >= next_render:
            try:
                frames = encode_frames(simulation)
                state = simulation.state()
                publications.publish(state, frames)
                dirty = False
            except Exception as exc:
                publish_error(exc)
            next_render = time.monotonic() + RENDER_INTERVAL


def port_number(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("The port must be an integer") from exc
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("Port range: 0-65535; 0 selects an available port")
    return port


def speed_factor(value: str) -> float:
    try:
        speed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Speed must be a number") from exc
    if not math.isfinite(speed) or not 0.25 <= speed <= 20.0:
        raise argparse.ArgumentTypeError("Speed must be finite and between 0.25 and 20")
    return speed


def main() -> int:
    parser = argparse.ArgumentParser(description="Local UR3Draw MuJoCo viewer (simulation, not a physical robot)")
    parser.add_argument("--port", type=port_number, default=0, help="Local HTTP port; default selects an available port")
    parser.add_argument("--mode", choices=("brush", "camera"), default="brush",
                        help="Brush calligraphy or live pencil camera-feedback drawing")
    parser.add_argument("--target", choices=TARGET_NAMES, default="geometry",
                        help="Camera-mode target; Mona Lisa keeps the full composition in grayscale or color")
    parser.add_argument("--speed", type=speed_factor, default=None,
                        help="Requested wall-clock speed, without skipping physics rows; default: 1, Mona Lisa: 8")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "UR3Draw", help="Upstream UR3Draw directory")
    args = parser.parse_args()
    if args.mode != "camera" and args.target != "geometry":
        parser.error("--target is only available with --mode camera")
    publications = Publications()
    commands: queue.Queue[str] = queue.Queue(maxsize=32)
    simulation: Simulation | None = None
    server: ViewerServer | None = None
    server_thread: threading.Thread | None = None

    def terminate(signum: int, frame: object) -> None:
        # Do not raise asynchronously while queue/condition locks are being restored.
        publications.stop_requested = True

    previous_term = signal.signal(signal.SIGTERM, terminate)
    exit_code = 0
    try:
        html = Path(__file__).with_suffix(".html").read_bytes()
        server = ViewerServer(args.port, publications, commands, html)
        if args.mode == "camera":
            from camera_targets import load_drawing
            from ur3_camera_runtime import UR3CameraSimulation
            drawing = load_drawing(args.target)
            simulation = UR3CameraSimulation(args.root.resolve(), drawing)
            publications.requested_speed = drawing.recommended_speed if args.speed is None else args.speed
        else:
            simulation = UR3Simulation(args.root.resolve())
            publications.requested_speed = 1.0 if args.speed is None else args.speed
        frames = encode_frames(simulation)
        publications.publish(simulation.state(), frames)
        server_thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, name="ur3-http", daemon=True
        )
        server_thread.start()
        if not server.serving.wait(timeout=5.0):
            raise RuntimeError("The HTTP server did not become ready")
        print(f"UR3_VIEWER_READY http://127.0.0.1:{server.server_port}/", flush=True)
        run_loop(simulation, publications, commands)
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc(file=sys.stderr)
        exit_code = 1
    finally:
        publications.close()
        if server is not None:
            if server_thread is not None and server_thread.is_alive():
                server.shutdown()
            server.server_close()
        if server_thread is not None:
            server_thread.join(timeout=2.0)
        if simulation is not None:
            try:
                simulation.close()
            except Exception:
                traceback.print_exc(file=sys.stderr)
                exit_code = 1
        signal.signal(signal.SIGTERM, previous_term)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
