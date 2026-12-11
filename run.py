"""FEDSHIELD launcher.

    python run.py                  # dashboard on http://127.0.0.1:8000
    python run.py --public         # reachable from other devices on the LAN
    python run.py --host 0.0.0.0   # explicit bind address
    python run.py --port 8080      # custom port
    python run.py --no-browser     # headless (lab VM / server)

`--public` binds to 0.0.0.0 and prints the LAN address(es) that classmates or a
projector machine can open in a browser. Flower training still uses localhost
for the server/client subprocesses, so nothing changes in the FL pipeline.
"""

from __future__ import annotations

import argparse
import os
import socket
import threading
import time
import webbrowser


def _lan_addresses() -> list[str]:
    """Best-effort list of this machine's LAN IPv4 addresses, best first."""
    primary: str | None = None
    discovered: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith(("127.", "169.254.")):
                discovered.add(ip)
    except OSError:
        pass
    # The default-route probe identifies the adapter that actually has traffic.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            ip = probe.getsockname()[0]
            if not ip.startswith(("127.", "169.254.")):
                primary = ip
    except OSError:
        pass

    def rank(ip: str) -> tuple[int, str]:
        if ip.startswith("192.168."):
            return (0, ip)
        if ip.startswith("10."):
            return (1, ip)
        if ip.startswith("172."):
            return (2, ip)
        return (3, ip)

    ordered: list[str] = []
    if primary:
        ordered.append(primary)
    ordered.extend(ip for ip in sorted(discovered, key=rank) if ip not in ordered)
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FEDSHIELD dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--public",
        action="store_true",
        help="listen on all interfaces so other devices on the Wi-Fi/LAN can connect",
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--reload", action="store_true", help="auto-reload for development")
    args = parser.parse_args()

    if args.public and args.host == "127.0.0.1":
        args.host = "0.0.0.0"

    public = args.host in ("0.0.0.0", "::")
    url = f"http://{args.host}:{args.port}"
    lan_urls = [f"http://{ip}:{args.port}" for ip in _lan_addresses()] if public else []

    os.environ["FEDSHIELD_URL"] = lan_urls[0] if lan_urls else url
    print("=" * 68)
    print("  FEDSHIELD - Federated Learning Cyber Threat Detection")
    if public:
        print(f"  This machine : http://127.0.0.1:{args.port}")
        if lan_urls:
            for lan in lan_urls:
                print(f"  Share on LAN : {lan}")
        else:
            print("  No LAN address detected; check the network adapter.")
        print("  Devices on the same Wi-Fi/LAN can open a Share URL above.")
        print("  If the page does not load remotely, open PowerShell as")
        print("  administrator once and allow the port:")
        print(
            f'    New-NetFirewallRule -DisplayName "FEDSHIELD {args.port}" '
            f"-Direction Inbound -Protocol TCP -LocalPort {args.port} -Action Allow"
        )
    else:
        print(f"  Dashboard : {url}")
        print("  Local only. Use --public to let other devices connect.")
    print("  First start builds three synthetic silos + audit holdout.")
    print("  Then click 'Run full demo' on the Federated Learning page.")
    print("=" * 68)

    if not args.no_browser:
        open_url = lan_urls[0] if lan_urls else f"http://127.0.0.1:{args.port}"

        def _open() -> None:
            time.sleep(2.5)
            webbrowser.open(open_url)

        threading.Thread(target=_open, daemon=True).start()

    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
