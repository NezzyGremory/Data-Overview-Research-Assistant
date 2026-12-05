"""Discord Rich Presence lewat IPC lokal Discord, tanpa dependensi tambahan.

Memakai Application ID bawaan DORA, atau ``DISCORD_CLIENT_ID`` jika diisi (dari
https://discord.com/developers/applications). Matikan dengan
``DISCORD_RPC_ENABLED=0``. Semua I/O berjalan di thread latar; kegagalan
(Discord tidak berjalan, pipe tertutup) diabaikan dan dicoba lagi berkala.
"""

from __future__ import annotations

import json
import os
import queue
import struct
import sys
import threading
import time
import uuid

_OP_HANDSHAKE = 0
_OP_FRAME = 1
_OP_CLOSE = 2

_RETRY_SECONDS = 15.0

# Application ID bawaan DORA (bukan rahasia); bisa ditimpa DISCORD_CLIENT_ID.
DEFAULT_CLIENT_ID = "1578618182606782474"


class DiscordPresence:
    def __init__(self, client_id: str):
        self.client_id = client_id
        self._pipe = None
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._latest: dict | None = None
        self._start_timestamp = int(time.time())
        self._thread = threading.Thread(
            target=self._run, name="DiscordPresence", daemon=True
        )

    # ---------------------------------------------------------------- public
    def start(self) -> None:
        self._thread.start()

    def update(self, details: str, state: str | None = None) -> None:
        activity = {
            "details": details[:128],
            "timestamps": {"start": self._start_timestamp},
            "assets": {
                "large_image": os.getenv("DISCORD_LARGE_IMAGE", "dora_logo"),
                "large_text": "DORA - Dataset Research",
            },
        }
        if state:
            activity["state"] = state[:128]
        self._queue.put(activity)

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(None)
        self._thread.join(timeout=2.0)

    # --------------------------------------------------------------- worker
    def _run(self) -> None:
        next_connect = 0.0
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                item = ...
            if item is None:
                break
            if item is not ...:
                self._latest = item

            if self._pipe is None:
                if time.monotonic() < next_connect:
                    continue
                if not self._connect():
                    next_connect = time.monotonic() + _RETRY_SECONDS
                    continue
                item = self._latest  # kirim ulang status terakhir setelah reconnect

            if item is not ... and item is not None:
                if not self._send_activity(item):
                    self._disconnect()
                    next_connect = time.monotonic() + _RETRY_SECONDS

        if self._pipe is not None:
            self._send_activity(None)
            self._disconnect()

    def _connect(self) -> bool:
        for index in range(10):
            path = self._pipe_path(index)
            if path is None:
                return False
            try:
                pipe = open(path, "r+b", buffering=0)
            except OSError:
                continue
            self._pipe = pipe
            try:
                self._write(_OP_HANDSHAKE, {"v": 1, "client_id": self.client_id})
                op, data = self._read()
                if op == _OP_FRAME and data.get("evt") == "READY":
                    return True
            except (OSError, ValueError, struct.error):
                pass
            self._disconnect()
        return False

    @staticmethod
    def _pipe_path(index: int) -> str | None:
        # Hanya Windows: named pipe bisa dibuka seperti file biasa.
        if sys.platform == "win32":
            return rf"\\.\pipe\discord-ipc-{index}"
        return None

    def _send_activity(self, activity: dict | None) -> bool:
        payload = {
            "cmd": "SET_ACTIVITY",
            "args": {"pid": os.getpid(), "activity": activity},
            "nonce": uuid.uuid4().hex,
        }
        try:
            self._write(_OP_FRAME, payload)
            self._read()
            return True
        except (OSError, ValueError, struct.error, AttributeError):
            return False

    def _write(self, op: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self._pipe.write(struct.pack("<II", op, len(data)) + data)

    def _read(self) -> tuple[int, dict]:
        header = self._read_exact(8)
        op, length = struct.unpack("<II", header)
        body = self._read_exact(length) if length else b"{}"
        return op, json.loads(body.decode("utf-8"))

    def _read_exact(self, size: int) -> bytes:
        chunks = b""
        while len(chunks) < size:
            chunk = self._pipe.read(size - len(chunks))
            if not chunk:
                raise OSError("Discord IPC pipe closed")
            chunks += chunk
        return chunks

    def _disconnect(self) -> None:
        pipe, self._pipe = self._pipe, None
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass


def create_presence() -> DiscordPresence | None:
    """Kembalikan instance yang sudah berjalan, atau None jika tidak aktif."""
    if sys.platform != "win32":
        return None
    if os.getenv("DISCORD_RPC_ENABLED", "1").strip().lower() in {"0", "false", "no", "off"}:
        return None
    client_id = os.getenv("DISCORD_CLIENT_ID", "").strip() or DEFAULT_CLIENT_ID
    if not client_id.isdigit():
        return None
    presence = DiscordPresence(client_id)
    presence.start()
    return presence
