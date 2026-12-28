"""A small WebSocket client for programs on this machine. Every output lives on a plain thread, and this keeps asyncio out of there."""
import base64
import os
import socket
import struct


class Socket:
    def __init__(self, host, port, path, timeout=2.0):
        self.s = socket.create_connection((host, port), timeout)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        self.rest = b""
        while b"\r\n\r\n" not in self.rest:
            self.rest += self._more()
        head, self.rest = self.rest.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            self.close()
            raise OSError("not a WebSocket")

    def _more(self):
        b = self.s.recv(65536)
        if not b:
            raise OSError("the other side hung up")
        return b

    def _take(self, n):
        while len(self.rest) < n:
            self.rest += self._more()
        b, self.rest = self.rest[:n], self.rest[n:]
        return b

    def _frame(self, code, data):
        mask, n = os.urandom(4), len(data)
        size = bytes((0x80 | n,)) if n < 126 else b"\xfe" + struct.pack(">H", n) if n < 65536 else b"\xff" + struct.pack(">Q", n)
        self.s.sendall(bytes((0x80 | code,)) + size + mask + bytes(b ^ mask[i & 3] for i, b in enumerate(data)))

    def send(self, text):
        self._frame(1, text.encode())

    def receive(self, timeout=2.0):
        """The next text message."""
        self.s.settimeout(max(timeout, .01))
        text = b""
        while True:
            a, b = self._take(2)
            n = b & 127
            n = struct.unpack(">H", self._take(2))[0] if n == 126 else struct.unpack(">Q", self._take(8))[0] if n == 127 else n
            data = self._take(n)
            if a & 15 == 8:
                raise OSError("the other side hung up")
            if a & 15 == 9:
                self._frame(10, data)
            elif a & 15 in (0, 1, 2):
                text += data
                if a & 0x80:
                    return text.decode()

    def close(self):
        self.s.close()
