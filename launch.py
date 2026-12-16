"""Reuse a running local assistant or reserve an available loopback port."""
import socket
import webbrowser

import httpx
import uvicorn

from check_groq import check

HOST = "127.0.0.1"


def is_assistant(url: str) -> bool:
    """Check the app identity and local storage health."""
    try:
        with httpx.Client(timeout=2, trust_env=False) as client:
            info = client.get(url + "/openapi.json").json()["info"]
            return (info["title"] == "College Notes RAG Assistant"
                    and client.get(url + "/health").json()["status"] == "ok")
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        return False


def main() -> None:
    """Reuse the existing server or pass a reserved socket to Uvicorn."""
    with socket.socket() as sock:
        for port in range(8000, 8011):
            url = f"http://{HOST}:{port}"
            try:
                sock.bind((HOST, port))
            except OSError as exc:
                if exc.errno not in (10048, 10013, 98):
                    raise
                if is_assistant(url):
                    print(f"Assistant already running. Opening {url}")
                    webbrowser.open(url)
                    return
                continue
            print("Checking provider access without sending notes...")
            if not check():
                raise SystemExit("Chat check failed. See the message above.")
            print(f"Open {url} once startup completes. Keep this window open.")
            config = uvicorn.Config("app.main:app", host=HOST, port=port)
            server = uvicorn.Server(config)
            server.run(sockets=[sock])
            if not server.started:
                raise SystemExit(1)
            return
    raise SystemExit("Ports 8000 through 8010 are unavailable.")


if __name__ == "__main__":
    main()
