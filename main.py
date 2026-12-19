#!/usr/bin/env python3
"""
Indian Sign Language Recognition System
Main Entry Point

Default: Launches the local FastAPI Web Studio at http://127.0.0.1:8000
Legacy Desktop UI: python main.py --desktop
"""

import argparse
import ipaddress
import logging
import os
import sys
import threading
import time
import webbrowser

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from utils.pastebin import delete_paste, upload_file_to_pastebin

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_loopback_host(host: str) -> bool:
    """Return True only if host explicitly targets a local loopback interface."""
    cleaned = (host or "").strip().lower()
    if cleaned in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_bind_options(
    host: str,
    api_token: str = "",
    allow_unauthenticated_network: bool = False,
) -> None:
    """
    Prevent accidental exposure of camera, speech, and upload endpoints on LAN/WAN.

    Non-loopback binding requires either an explicit API token or the explicit
    --allow-unauthenticated-network acknowledgement flag.
    """
    if is_loopback_host(host):
        return
    if api_token:
        return
    if allow_unauthenticated_network:
        logging.warning(
            "SECURITY WARNING: Binding to non-loopback host '%s' without authentication. "
            "Do not expose this prototype directly to untrusted networks.",
            host,
        )
        return
    raise ValueError(
        f"Refusing to bind to non-loopback host '{host}' because this prototype has no "
        "built-in user accounts. Use 127.0.0.1 (default), pass --api-token / set ISL_API_TOKEN, "
        "or pass --allow-unauthenticated-network explicitly on a trusted local network."
    )


def run_web_server(
    host: str = config.DEFAULT_HOST,
    port: int = config.DEFAULT_PORT,
    open_browser: bool = True,
    api_token: str = config.ISL_API_TOKEN,
    allow_unauthenticated_network: bool = False,
):
    """Launch the FastAPI + Uvicorn web studio and open the local browser."""
    validate_bind_options(
        host=host,
        api_token=api_token,
        allow_unauthenticated_network=allow_unauthenticated_network,
    )
    if api_token:
        os.environ["ISL_API_TOKEN"] = api_token

    import uvicorn

    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{display_host}:{port}"
    print("=" * 60)
    print("SIGN HARBOUR - Indian Sign Language AI Web Studio (Prototype)")
    print("=" * 60)
    print(f"  Bind Host: {host}")
    print(f"  Web UI:    {url}")
    if api_token:
        print("  API Auth:  Token required for control/upload routes")
    print("=" * 60)

    if open_browser:
        def _open():
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run("web.server:app", host=host, port=port, log_level="info")


def _confirm_external_pastebin(file_path: str, preconfirmed: bool) -> bool:
    if preconfirmed:
        return True
    print(
        f"WARNING: This action uploads '{file_path}' off your machine to pastebin.com.",
        file=sys.stderr,
    )
    if not sys.stdin or not sys.stdin.isatty():
        return False
    reply = input("Type 'yes' to upload this file externally: ").strip().lower()
    return reply == "yes"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ISL Recognition System (Local Web Studio + Legacy Desktop + Optional CLI)",
        add_help=False,
    )
    parser.add_argument("--paste", type=str, help="Explicitly upload a local text file to Pastebin (requires ENABLE_PASTEBIN=True & PASTEBIN_API_KEY)")
    parser.add_argument("--confirm-external-upload", action="store_true", help="Confirm external transfer for --paste without interactive prompt")
    parser.add_argument("--delete", type=str, help="Delete a paste by its key (requires User Key)")
    parser.add_argument("--desktop", action="store_true", help="Launch legacy CustomTkinter desktop UI")
    parser.add_argument("--host", type=str, default=config.DEFAULT_HOST, help="Web server host (default: 127.0.0.1 loopback only)")
    parser.add_argument("--port", type=int, default=config.DEFAULT_PORT, help="Web server port (default: 8000)")
    parser.add_argument("--api-token", type=str, default=config.ISL_API_TOKEN, help="Require X-API-Token / Bearer token on control & upload routes")
    parser.add_argument("--allow-unauthenticated-network", action="store_true", help="Explicitly allow binding to a non-loopback host without auth")
    parser.add_argument("--cloud", action="store_true", help="Enable cloud mode (browser getUserMedia webcam + browser TTS, no server camera)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    parser.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS, help="Show this help message and exit")

    args, _ = parser.parse_known_args()

    if getattr(args, "paste", None):
        if not config.ENABLE_PASTEBIN or not config.PASTEBIN_API_KEY:
            print("Pastebin upload is disabled or PASTEBIN_API_KEY is missing.", file=sys.stderr)
            sys.exit(1)
        if not _confirm_external_pastebin(args.paste, args.confirm_external_upload):
            print("External Pastebin upload cancelled.", file=sys.stderr)
            sys.exit(1)
        logging.info("Uploading %s to Pastebin...", args.paste)
        result = upload_file_to_pastebin(args.paste)
        print(f"\nResponse: {result}\n")
        sys.exit(0 if not result.startswith("Error:") else 1)

    if getattr(args, "delete", None):
        logging.info("Deleting paste %s...", args.delete)
        success = delete_paste(args.delete)
        if success:
            print(f"\nResponse: Successfully deleted paste {args.delete}\n")
        else:
            print(f"\nResponse: Failed to delete paste {args.delete}\n")
        sys.exit(0 if success else 1)

    if args.cloud:
        os.environ["ISL_CLOUD_MODE"] = "True"
        config.CLOUD_MODE = True

    if args.desktop:
        from ui.app import main as desktop_main
        desktop_main()
    else:
        try:
            run_web_server(
                host=args.host,
                port=args.port,
                open_browser=not args.no_browser,
                api_token=args.api_token,
                allow_unauthenticated_network=args.allow_unauthenticated_network,
            )
        except ValueError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            sys.exit(2)
