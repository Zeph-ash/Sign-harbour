#!/usr/bin/env python3
"""
Indian Sign Language Recognition System
Main Entry Point

Default: Launches the FastAPI Web UI at http://127.0.0.1:8000
Legacy Desktop UI: python main.py --desktop
"""

import argparse
import logging
import os
import sys
import threading
import time
import webbrowser

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.pastebin import delete_paste, upload_file_to_pastebin

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def run_web_server(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True):
    """Launch the FastAPI + Uvicorn web studio and open the browser."""
    import uvicorn

    url = f"http://{host}:{port}"
    print("=" * 60)
    print("SIGN HARBOUR - Indian Sign Language AI Web Studio")
    print("=" * 60)
    print(f"  Web UI:  {url}")
    print("  Standards: IS 13252 & IS 16333 Ready")
    print("=" * 60)

    if open_browser:
        def _open():
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run("web.server:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ISL Recognition System (Web Studio + Legacy Desktop + CLI)",
        add_help=False,
    )
    parser.add_argument("--paste", type=str, help="Upload a file to Pastebin")
    parser.add_argument("--delete", type=str, help="Delete a paste by its key (requires User Key)")
    parser.add_argument("--desktop", action="store_true", help="Launch legacy CustomTkinter desktop UI")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Web server port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    parser.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS, help="Show this help message and exit")

    args, _ = parser.parse_known_args()

    if getattr(args, "paste", None):
        logging.info(f"Uploading {args.paste} to Pastebin...")
        result = upload_file_to_pastebin(args.paste)
        print(f"\nResponse: {result}\n")
        sys.exit(0)

    if getattr(args, "delete", None):
        logging.info(f"Deleting paste {args.delete}...")
        success = delete_paste(args.delete)
        if success:
            print(f"\nResponse: Successfully deleted paste {args.delete}\n")
        else:
            print(f"\nResponse: Failed to delete paste {args.delete}\n")
        sys.exit(0 if success else 1)

    if args.desktop:
        from ui.app import main as desktop_main
        desktop_main()
    else:
        run_web_server(host=args.host, port=args.port, open_browser=not args.no_browser)
