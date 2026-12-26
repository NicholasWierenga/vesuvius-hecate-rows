"""Serve a single trusted local Hecate pair to a private browser tab."""
import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import sys
import tempfile
import threading
import urllib.parse
import webbrowser
from zipfile import ZipFile

from numcodecs import blosc
import zarr
from pair_data import Pair

HERE = Path(__file__).absolute().parent
ASSETS = {"": ("index.html", "text/html; charset=utf-8"),
          "app.js": ("app.js", "text/javascript; charset=utf-8"),
          "style.css": ("style.css", "text/css; charset=utf-8")}


def arguments(query, names):
    values = urllib.parse.parse_qs(query, strict_parsing=True, max_num_fields=len(names),
                                   keep_blank_values=True)
    if values.keys() != set(names):
        raise ValueError("Unexpected parameters")
    numbers = []
    for key in names:
        items = values[key]
        if len(items) != 1 or not re.fullmatch(r"0|[1-9][0-9]{0,9}", items[0]):
            raise ValueError("Expected a zero-based integer")
        numbers.append(int(items[0]))
    return numbers


class LocalServer(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True
    request_queue_size = 12

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(10)
        return sock, addr

    def handle_error(self, request, client_address):
        # Browser disconnects never log URLs, coordinates or data paths.
        pass


def server_for(pair, *, generated=False):
    prefix = "/" + secrets.token_urlsafe(24) + "/"
    if HERE.is_file():
        with ZipFile(HERE) as archive:
            assets = {k: (mime, archive.read(name)) for k, (name, mime) in ASSETS.items()}
    else:
        assets = {k: (mime, (HERE / name).read_bytes()) for k, (name, mime) in ASSETS.items()}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *args):
            pass

        def reply(self, status, content=b"", mime="application/json"):
            if not isinstance(content, bytes):
                content = json.dumps(content, separators=(",", ":"), allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: data:; "
                             "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            host = f"127.0.0.1:{self.server.server_port}"
            if (self.headers.get_all("Host") != [host]
                    or self.headers.get("Origin", "http://" + host) != "http://" + host
                    or self.headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin")):
                return self.reply(403)
            path, _, query = self.path.partition("?")
            if not path.startswith(prefix):
                return self.reply(404)
            name = path[len(prefix):]
            if name in assets and not query:
                mime, raw = assets[name]
                return self.reply(200, raw, mime)
            if name == "info" and not query:
                return self.reply(200, dict(pair.info(), generated=generated or pair.generated))
            if name not in ("map", "point"):
                return self.reply(404)
            try:
                args = arguments(query, ("x", "y", "w", "h", "ow", "oh") if name == "map" else ("x", "y"))
                # Serialize all large decodes. Concurrent requests share one bounded cache.
                with lock:
                    if name == "map":
                        result = pair.map_png(*args)
                        mime = "image/png"
                    else:
                        result = pair.inspect(*args)
                        mime = "application/json"
            except (KeyError, ValueError, TypeError, OSError, RuntimeError, OverflowError):
                return self.reply(422, {"error": "Region unavailable. Check the bounds and original bundle."})
            return self.reply(200, result, mime)

        def do_POST(self):
            self.reply(405)
        do_PUT = do_DELETE = do_HEAD = do_OPTIONS = do_POST

    server = LocalServer(("127.0.0.1", 0), Handler)
    return server, f"http://127.0.0.1:{server.server_port}{prefix}"


@contextmanager
def open_pair(bundle):
    if bundle is not None:
        pair = Pair(bundle)
        try:
            yield pair
        finally:
            pair.close()
        return
    from demo import make_demo
    with tempfile.TemporaryDirectory(prefix="depth-desk-") as work:
        pair = Pair(make_demo(Path(work) / "generated"))
        try:
            yield pair
        finally:
            pair.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bundle", type=Path, nargs="?", help="Complete trusted local paired output directory")
    parser.add_argument("--demo", action="store_true", help="Use only generated values in a temporary directory")
    parser.add_argument("--open", action="store_true", help="Open this local URL in your default browser")
    args = parser.parse_args()
    if args.demo == (args.bundle is not None):
        parser.error("Choose --demo or supply one complete local bundle.")
    blosc.set_nthreads(1)
    try:
        with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}), open_pair(args.bundle) as pair:
            server, url = server_for(pair, generated=args.demo)
            with server:
                print("Depth Desk | Ctrl+C stops this private local server.")
                print(url, flush=True)
                if args.open:
                    webbrowser.open_new_tab(url)
                server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError):
        print("Unable to open this local pair. Check its format, completeness and dependencies.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
