"""Start the local Dental Studio FastAPI backend + 3D viewer, or reuse its existing server."""
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial
from urllib.request import urlopen
import argparse
import json
import sys
import threading
import webbrowser
from public_files import public_path


class PublicFileHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        if public_path(self.path) is None:
            self.send_error(404, 'Not found')
            return None
        return super().send_head()

    def list_directory(self, path):
        self.send_error(404, 'Not found')
        return None

ROOT = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:8765"
URL = BASE + "/real-cbct.html?case=AI_ToothFairy3F_016_refined"


def existing_server() -> bool:
    try:
        with urlopen(BASE + "/api/health", timeout=1.5) as response:
            return json.load(response).get("status") == "ok"
    except Exception:
        pass
    try:
        with urlopen(BASE + "/assets/real-cbct/cases.json", timeout=1.5) as response:
            return "cases" in json.load(response)
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Check the launcher without opening a browser")
    parser.add_argument("--no-browser", action="store_true", help="Start server without auto-opening browser")
    args = parser.parse_args()

    if not (ROOT / "real-cbct.html").is_file():
        print("Missing real-cbct.html. Keep this launcher inside the project folder.")
        return 1
    if args.check:
        print("Project files: OK")
        print("Existing local server:", "ready" if existing_server() else "not running")
        return 0
    if existing_server():
        if not args.no_browser:
            webbrowser.open(URL)
        print("Dental Studio local server is already running.")
        return 0

    print("DENTAL STUDIO - LOCAL BACKEND (FastAPI + SQLite)")
    print(URL)
    print("Keep this window open while using the app. Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(URL)).start()

    try:
        import uvicorn

        backend_dir = str((ROOT / "backend").resolve())
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
        from server import app as fastapi_app

        uvicorn.run(fastapi_app, host="127.0.0.1", port=8765, log_level="warning")
        return 0
    except ImportError:
        print("Note: FastAPI/Uvicorn not installed; falling back to static HTTP server.")
    except OSError:
        print("Port 8765 is used by another program. Close that program and try again.")
        return 1

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8765), partial(PublicFileHandler, directory=str(ROOT)))
    except OSError:
        print("Port 8765 is used by another program. Close that program and try again.")
        return 1
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
