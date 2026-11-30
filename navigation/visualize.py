"""Open the live navigation simulator in a local browser."""

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from time import monotonic

import torch

from navigation.simulator import Simulation

# Slightly shorter than the browser's 145 ms poll interval. Multiple tabs still
# share one simulation clock rather than each advancing the walk independently.
TICK_INTERVAL_SECONDS = 0.14
MAX_COMMAND_BYTES = 1024

ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/plots.js": ("plots.js", "text/javascript"),
    "/heatmaps.js": ("heatmaps.js", "text/javascript"),
    "/canvas.js": ("canvas.js", "text/javascript"),
}


class ViewerHandler(BaseHTTPRequestHandler):
    """Serve viewer assets and serialize commands against one shared simulation."""

    def log_message(self, *args):
        # Frame requests are routine; keep the launch URL visible in the terminal.
        pass

    def _reply(self, status, data, content_type):
        """Send one uncached response, tolerating a tab closing during delivery."""
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The tab closed during a frame.

    def _frame(self, command=None):
        """Apply a command under the shared lock; an early tick only reads state."""
        with self.server.sim_lock:
            sim = self.server.simulation
            # Two tabs on this simulator share one walk and one playback speed.
            if command == {"name": "tick"}:
                now = monotonic()
                if now < self.server.next_tick:
                    command = None
                else:
                    self.server.next_tick = now + TICK_INTERVAL_SECONDS
            if command is None:
                state = sim.state()
            else:
                state = sim.command(**command)
        state["checkpoint"] = self.server.checkpoint_name
        data = json.dumps(state, allow_nan=False, separators=(",", ":")).encode()
        self._reply(200, data, "application/json")

    def do_GET(self):
        if self.path == "/api/state":
            self._frame()
        elif self.path in ASSETS:
            name, content_type = ASSETS[self.path]
            data = files("navigation").joinpath("web", name).read_bytes()
            self._reply(200, data, content_type)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/command":
            self.send_error(404)
            return
        # Accept commands from this viewer, not a page hosted on another origin.
        if self.headers.get("Origin", self.server.url) != self.server.url:
            self.send_error(403)
            return
        # Reject forms and other non-JSON request bodies before reading them.
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            # Commands are small; reject empty or oversized bodies.
            if not 0 < length <= MAX_COMMAND_BYTES:
                raise ValueError("Invalid command length")
            command = json.loads(self.rfile.read(length))
            if not isinstance(command, dict) or set(command) - {"name", "value"}:
                raise ValueError("Invalid command")
            self._frame(command)
        except (TypeError, ValueError) as error:
            self._reply(400, str(error).encode(), "text/plain")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--port", type=int, default=0, help="Local port (0 selects a free port)."
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Print the URL without opening a tab."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    simulation = Simulation(args.checkpoint, args.seed)
    with ThreadingHTTPServer(("127.0.0.1", args.port), ViewerHandler) as server:
        server.simulation = simulation
        server.sim_lock = threading.Lock()
        server.next_tick = 0.0
        server.checkpoint_name = args.checkpoint.name
        server.url = f"http://127.0.0.1:{server.server_port}"
        print(f"Navigation simulator: {server.url}/", flush=True)
        if not args.no_browser:
            webbrowser.open(server.url + "/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            simulation.env.close()


if __name__ == "__main__":
    main()
