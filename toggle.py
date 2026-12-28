"""Lights on / off with one key. If 927 Lights is running this closes it; if not, this process becomes it."""
import http.client
import socket
import sys
from pathlib import Path


def is_running(port=8835):
    """Try to take the port. Connecting to it instead would hang for 2 s on Windows when nothing is there."""
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return False
        except OSError:
            return True


if __name__ == "__main__":
    if is_running():
        c = http.client.HTTPConnection("127.0.0.1", 8835, timeout=3)
        c.request("POST", "/stop")
        c.getresponse()
    else:
        sys.path.insert(0, str(Path(__file__).parent))
        from lights import engine
        engine.main()
