"""Small HTTP helpers (standard library only) for the ElevenLabs REST API."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid

API = "https://api.elevenlabs.io"


class VoiceServiceError(RuntimeError):
    pass


def _send(req: urllib.request.Request, timeout: int) -> bytes:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https host)
            return resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        hint = " Check ELEVENLABS_API_KEY." if exc.code in (401, 403) else ""
        raise VoiceServiceError(f"ElevenLabs answered {exc.code}: {detail}{hint}") from None
    except urllib.error.URLError as exc:
        raise VoiceServiceError(f"couldn't reach ElevenLabs: {exc.reason}") from None


def post_multipart(path: str, api_key: str, fields: list[tuple[str, str]], file_field: str,
                   filename: str, content: bytes, mime: str, timeout: int = 120) -> dict:
    boundary = uuid.uuid4().hex
    body = bytearray()
    for name, value in fields:
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
    body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
             f"Content-Type: {mime}\r\n\r\n").encode()
    body += content + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(API + path, data=bytes(body), method="POST", headers={
        "xi-api-key": api_key,
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Accept": "application/json",
    })
    return json.loads(_send(req, timeout))


def post_json(path: str, api_key: str, payload: dict, timeout: int = 120) -> bytes:
    req = urllib.request.Request(API + path, data=json.dumps(payload).encode(), method="POST", headers={
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    })
    return _send(req, timeout)
