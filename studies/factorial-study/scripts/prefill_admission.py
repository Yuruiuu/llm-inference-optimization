"""Track token reservations until the upstream emits its first content event."""
import json


class FirstContent:
    """Inspect OpenAI SSE without changing any bytes forwarded to the client."""

    def __init__(self):
        self.pending = bytearray()

    def feed(self, chunk):
        self.pending.extend(chunk)
        while (end := self.pending.find(b"\n")) >= 0:
            line = bytes(self.pending[:end]).strip()
            del self.pending[:end + 1]
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                return False
            try:
                event = json.loads(data)
            except (ValueError, UnicodeError):
                continue
            if any(choice.get("delta", {}).get("content") for choice in event.get("choices", [])):
                return True
        return False
