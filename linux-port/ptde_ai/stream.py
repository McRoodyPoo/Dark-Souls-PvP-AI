"""Auto-stream (user 2026-11-28): "OBS starts a stream when bot king starts an invasion and then ends the
stream once he's home ... so that streams aren't full of dead space where he's just waiting at home."

Live = away from home (chr_type known and not 0/8: summoned/invading as a red phantom). Home = 0/8. A
loading screen (chr_type unreadable) changes nothing. The stream starts as soon as he's away and stops
STOP_DELAY_S (5 min) after he's back home, so a quick next invasion stays in the same stream.

Talks to OBS over obs-websocket v5 (built into OBS 28+, Tools > WebSocket Server Settings > Enable).
The password is read from OBS's own config, so it never sits in this project. Everything network runs on a
background thread: a slow or closed OBS never holds the bot's tick. With no fresh word from the bot for
STALE_S (bot hung / game gone), the stream stops. Exiting the bot leaves the stream as it is: a hot reload or
restart mid-invasion mustn't cut it, and the next bot run takes over (home at start -> stops after the delay).

Stdlib only (minimal websocket client: localhost, text frames) - the venv has no websocket package.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import threading
import time
from pathlib import Path

HOST = os.environ.get("OBS_WS_HOST", "127.0.0.1")
PORT = int(os.environ.get("OBS_WS_PORT", "4455"))
OBS_WS_CONFIG = Path.home() / ".config/obs-studio/plugin_config/obs-websocket/config.json"
STOP_DELAY_S = 300.0      # home this long before the stream stops (user 2026-11-28: 5 min, "just in case
                          # he gets a quick invade")
STALE_S = 90.0            # no known chr_type for this long (bot hung, game crashed): stop
POLL_S = 1.0
START_BACKOFF_S = (20.0, 40.0, 80.0, 160.0, 300.0)   # StartStream that didn't go live (live 2026-11-28:
                          # Twitch closed every connection for a while after a stop - retrying every second
                          # only hammered it): wait this long before the next try
RETRY_S = 15.0            # reconnect interval while OBS is closed / its server is off
HOME_CHR_TYPES = {0, 8}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] stream: {msg}", flush=True)


class _WS:
    """Just enough RFC 6455 for obs-websocket on localhost."""

    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET / HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                           f"Sec-WebSocket-Protocol: obswebsocket.json\r\n"
                           f"Sec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("closed during handshake")
            head += chunk
        head, self.buf = head.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError(head.split(b"\r\n", 1)[0].decode(errors="replace"))

    def _read(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        n = len(payload)
        if n < 126:
            hdr = struct.pack("!BB", 0x80 | opcode, 0x80 | n)
        elif n < 65536:
            hdr = struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, n)
        else:
            hdr = struct.pack("!BBQ", 0x80 | opcode, 0x80 | 127, n)
        mask = os.urandom(4)
        self.sock.sendall(hdr + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def send(self, obj: dict) -> None:
        self._send_frame(0x1, json.dumps(obj).encode())

    def recv(self) -> dict:
        data = b""
        while True:
            b0, b1 = self._read(2)
            opcode, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._read(8))[0]
            mask = self._read(4) if b1 & 0x80 else None
            payload = self._read(n)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 0x8:
                raise ConnectionError(f"closed by OBS: {payload[2:].decode(errors='replace')}")
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            data += payload
            if b0 & 0x80:
                return json.loads(data)

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class OBS:
    def __init__(self):
        self.ws: _WS | None = None
        self.n = 0

    def connect(self) -> None:
        ws = _WS(HOST, PORT)
        hello = ws.recv()
        ident = {"rpcVersion": 1, "eventSubscriptions": 0}
        auth = hello.get("d", {}).get("authentication")
        if auth:
            pw = os.environ.get("OBS_WS_PASSWORD")
            if pw is None:
                pw = json.loads(OBS_WS_CONFIG.read_text()).get("server_password", "")
            secret = base64.b64encode(hashlib.sha256((pw + auth["salt"]).encode()).digest())
            ident["authentication"] = base64.b64encode(
                hashlib.sha256(secret + auth["challenge"].encode()).digest()).decode()
        ws.send({"op": 1, "d": ident})
        reply = ws.recv()
        if reply.get("op") != 2:
            ws.close()
            raise ConnectionError(f"identify failed: {reply}")
        self.ws = ws

    def request(self, rtype: str) -> dict:
        self.n += 1
        rid = str(self.n)
        self.ws.send({"op": 6, "d": {"requestType": rtype, "requestId": rid}})
        while True:
            msg = self.ws.recv()
            if msg.get("op") == 7 and msg["d"].get("requestId") == rid:
                st = msg["d"].get("requestStatus", {})
                if not st.get("result"):
                    raise RuntimeError(f"{rtype}: {st.get('code')} {st.get('comment', '')}")
                return msg["d"].get("responseData") or {}

    def close(self) -> None:
        if self.ws is not None:
            self.ws.close()
        self.ws = None


class AutoStream:
    """run_bot calls update(self_type) every tick; the thread does the rest."""

    def __init__(self):
        self.lock = threading.Lock()
        self.away = False
        self.home_since: float | None = None
        self.last_known = 0.0
        self.obs = OBS()
        self.thread = threading.Thread(target=self._run, name="autostream", daemon=True)
        self.thread.start()

    def update(self, self_type: int | None) -> None:
        if self_type is None:
            return
        now = time.monotonic()
        with self.lock:
            self.last_known = now
            if self_type in HOME_CHR_TYPES:
                if self.away or self.home_since is None:
                    self.home_since = now
                self.away = False
            else:
                self.away, self.home_since = True, None

    def wants(self) -> tuple[bool, bool] | None:
        """(start, keep): start only while away; keep through the tail after coming home. None: no reading
        from the bot yet - change nothing (live 2026-11-28 the thread connected before the first tick, read
        that as stale and stopped the stream mid-invasion)."""
        now = time.monotonic()
        with self.lock:
            if not self.last_known:
                return None
            if now - self.last_known > STALE_S:
                return False, False
            if self.away:
                return True, True
            return False, self.home_since is not None and now - self.home_since < STOP_DELAY_S

    def _run(self) -> None:
        warned, next_try = False, 0.0
        live = None
        fails, next_start = 0, 0.0
        while True:
            try:
                if self.obs.ws is None:
                    if time.monotonic() < next_try:
                        time.sleep(POLL_S)
                        continue
                    self.obs.connect()
                    _log("connected to OBS")
                    warned = False
                live = bool(self.obs.request("GetStreamStatus").get("outputActive"))
                w = self.wants()
                if w is None:
                    time.sleep(POLL_S)
                    continue
                start, keep = w
                if live:
                    fails = 0
                if start and not live and time.monotonic() >= next_start:
                    if fails:
                        _log(f"the last start didn't go live (OBS couldn't connect?) - try {fails + 1}")
                    self.obs.request("StartStream")
                    _log("away from home: stream starting")
                    next_start = time.monotonic() + START_BACKOFF_S[min(fails, len(START_BACKOFF_S) - 1)]
                    fails += 1
                elif live and not keep:
                    self.obs.request("StopStream")
                    _log("home: stream stopped")
            except (OSError, ConnectionError, ValueError, KeyError, RuntimeError) as e:
                if not warned:
                    _log(f"OBS problem ({e}) - is OBS open with its WebSocket server enabled? "
                         f"retrying every {RETRY_S:.0f} s")
                    warned = True
                self.obs.close()
                next_try = time.monotonic() + RETRY_S
            time.sleep(POLL_S)
