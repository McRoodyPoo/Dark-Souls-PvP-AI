"""Read ping from mctde-Link.

mctde-Link serves a local WebSocket for OBS (default port 39876) that sends, every ~33 ms:
  {"type":"mctde_hp","players":[{"isLocal":false,"hp":..,"maxHp":..,"ping":..,"truePing":..,
    "trueRtt":..,"pingSource":"true"|"cached"|"none","steamId":"..","name":".."}, ...]}
truePing is RTT / 2 over Steam's P2P channel, measured on a 1 ms thread (MCTDE_NetOverlay.cpp), and
needs the other player to run Link too; "cached" ping is the game's own, coarser. Network delay only:
the fixed local part is added in hollow/latency.py.

Stdlib only (a small WebSocket client); reads in a background thread. UNTESTED against a running
Link - written from its source.
"""
from __future__ import annotations

import base64
import json
import os
import socket
import struct
import threading

PORT = 39876


def parse(message: str) -> list[dict]:
    """The remote players' rows from one Link message ([] for anything else)."""
    try:
        data = json.loads(message)
    except ValueError:
        return []
    if not isinstance(data, dict) or data.get("type") != "mctde_hp":
        return []
    return [p for p in data.get("players", []) if not p.get("isLocal")]


def one_way_ms(player: dict) -> float | None:
    """Best one-way delay for a player row: true ping if Link has it, else the game's, else None."""
    if player.get("hasTruePing") and player.get("truePing", -1) >= 0:
        return float(player["truePing"])
    if player.get("hasPing") and player.get("ping", -1) >= 0:
        return float(player["ping"])
    return None


def read_frame(recv) -> str | None:
    """One text frame from a WebSocket byte source (`recv(n)` returns exactly n bytes or b'')."""
    head = recv(2)
    if len(head) < 2:
        return None
    opcode, length = head[0] & 0x0F, head[1] & 0x7F
    if length == 126:
        length = struct.unpack(">H", recv(2))[0]
    elif length == 127:
        length = struct.unpack(">Q", recv(8))[0]
    mask = recv(4) if head[1] & 0x80 else b""
    body = recv(length) if length else b""
    if mask:
        body = bytes(b ^ mask[i % 4] for i, b in enumerate(body))
    if opcode == 8:
        return None
    return body.decode("utf-8", "replace") if opcode == 1 else ""


class LinkClient:
    """Keeps the latest remote-player rows from Link; `ping_for(steam_id)` gives the one-way delay."""

    def __init__(self, host: str = "127.0.0.1", port: int = PORT):
        self.host, self.port = host, port
        self.players: list[dict] = []
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "LinkClient":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop = True

    def ping_for(self, steam_id: str | None = None) -> float | None:
        rows = [p for p in self.players if steam_id is None or p.get("steamId") == str(steam_id)]
        pings = [v for v in map(one_way_ms, rows) if v is not None]
        return pings[0] if pings else None

    def _run(self) -> None:
        while not self._stop:
            try:
                with socket.create_connection((self.host, self.port), timeout=2.0) as s:
                    key = base64.b64encode(os.urandom(16)).decode()
                    s.sendall((f"GET / HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nUpgrade: websocket\r\n"
                               f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
                    buf = b""
                    while b"\r\n\r\n" not in buf:
                        chunk = s.recv(1024)
                        if not chunk:
                            raise OSError("closed during handshake")
                        buf += chunk
                    rest = buf.split(b"\r\n\r\n", 1)[1]

                    def recv(n: int) -> bytes:
                        nonlocal rest
                        while len(rest) < n:
                            chunk = s.recv(4096)
                            if not chunk:
                                return b""
                            rest += chunk
                        out, rest = rest[:n], rest[n:]
                        return out
                    s.settimeout(5.0)
                    while not self._stop:
                        msg = read_frame(recv)
                        if msg is None:
                            break
                        if msg:
                            rows = parse(msg)
                            if rows:
                                self.players = rows
            except OSError:
                pass
            if not self._stop:
                threading.Event().wait(1.0)
