#!/usr/bin/env python3
"""Serve docs/site/ with optional HTTP Basic Auth password and optional cloudflared Quick Tunnel.

No Cloudflare account login required when using `--tunnel` (trycloudflare.com).

Examples:
  # Local preview only
  python scripts/serve_site.py --port 8080

  # Password-protected local + instant public HTTPS tunnel (trycloudflare.com)
  python scripts/serve_site.py --port 8080 --password "my-secret" --tunnel
"""
from __future__ import annotations

import argparse
import base64
import functools
import hmac
import http.server
import shutil
import signal
import socketserver
import subprocess
import sys
from pathlib import Path


class _ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_handler(directory: Path, password: str | None, username: str):
    expected_token = (
        base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        if password
        else None
    )

    class AuthStaticHandler(http.server.SimpleHTTPRequestHandler):
        def _is_authorized(self) -> bool:
            if expected_token is None:
                return True
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Basic "):
                return False
            provided = auth[6:].strip()
            # Accept either username:password or empty-username :password
            if hmac.compare_digest(provided, expected_token):
                return True
            alt = base64.b64encode(f":{password}".encode("utf-8")).decode("ascii")
            return hmac.compare_digest(provided, alt)

        def _send_auth_challenge(self) -> None:
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="LoopDiT-Lab Telemetry"')
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Authentication required.\n")

        def do_HEAD(self) -> None:
            if not self._is_authorized():
                self._send_auth_challenge()
                return
            super().do_HEAD()

        def do_GET(self) -> None:
            if not self._is_authorized():
                self._send_auth_challenge()
                return
            super().do_GET()

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

    return functools.partial(AuthStaticHandler, directory=str(directory))


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve LoopDiT-Lab static dashboard with optional password & cloudflared tunnel.")
    parser.add_argument("--dir", type=Path, default=Path("docs/site"))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--username", type=str, default="loopdit")
    parser.add_argument("--password", type=str, default=None, help="Optional HTTP Basic Auth password.")
    parser.add_argument("--tunnel", action="store_true", help="Also launch cloudflared Quick Tunnel (trycloudflare.com).")
    args = parser.parse_args()

    site_dir = args.dir.resolve()
    if not site_dir.exists():
        raise FileNotFoundError(f"Site directory not found: {site_dir}")

    handler = _make_handler(site_dir, args.password, args.username)
    server = _ReusableTCPServer((args.host, args.port), handler)

    auth_note = f"password-protected (user='{args.username}' or empty)" if args.password else "no password (local)"
    print(f"[serve_site] Serving {site_dir} at http://{args.host}:{args.port} ({auth_note})", flush=True)

    tunnel_proc: subprocess.Popen | None = None
    if args.tunnel:
        cf_bin = shutil.which("cloudflared") or str(Path.home() / ".local" / "bin" / "cloudflared")
        if not Path(cf_bin).exists():
            server.server_close()
            raise FileNotFoundError("cloudflared binary not found in PATH or ~/.local/bin/cloudflared")
        print(f"[serve_site] Starting cloudflared Quick Tunnel -> http://{args.host}:{args.port}", flush=True)
        tunnel_proc = subprocess.Popen([cf_bin, "tunnel", "--url", f"http://{args.host}:{args.port}"])

    def _shutdown(*_args) -> None:
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        server.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        server.serve_forever()
    finally:
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        server.server_close()


if __name__ == "__main__":
    main()
