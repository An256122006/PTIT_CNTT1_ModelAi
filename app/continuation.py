"""Context-preserving mid-generation handoff, overlap stitching, and /q session store."""

from __future__ import annotations

import time
from collections import OrderedDict
from threading import Lock
from typing import Any, Dict, List, Optional

CONTINUATION_PROMPT = (
    "The previous assistant response was interrupted or reached its token limit before finishing. "
    "Continue seamlessly from the exact point where the assistant's text ended. "
    "Do NOT repeat what was already written and do NOT apologize or add meta-commentary. "
    "Preserve the exact same language, tone, and formatting."
)


def build_continuation_messages(
    original_messages: List[Dict[str, Any]],
    partial_text: str,
) -> List[Dict[str, Any]]:
    """Build follow-up messages so the next ranked model continues without losing context."""
    clean_partial = partial_text.rstrip()
    if not clean_partial:
        return list(original_messages)
    return [
        *original_messages,
        {"role": "assistant", "content": clean_partial},
        {"role": "user", "content": CONTINUATION_PROMPT},
    ]


def stitch_continuation(prefix: str, suffix: str, max_overlap: int = 160) -> str:
    """Join prefix and continuation suffix cleanly, trimming accidental boundary repetition."""
    if not prefix:
        return suffix
    if not suffix:
        return prefix

    # Check if continuation repeats the tail of prefix (exact or whitespace-trimmed overlap)
    prefix_r = prefix.rstrip()
    suffix_l = suffix.lstrip()
    limit = min(len(prefix_r), len(suffix_l), max_overlap)

    overlap_len = 0
    for n in range(limit, 2, -1):
        if prefix_r.endswith(suffix_l[:n]):
            overlap_len = n
            break

    if overlap_len > 0:
        remainder = suffix_l[overlap_len:]
        return prefix_r + remainder

    # Insert a space only if both boundary characters are alphanumeric (avoid gluing two words)
    if (
        prefix
        and suffix
        and prefix[-1].isalnum()
        and suffix[0].isalnum()
    ):
        return f"{prefix} {suffix}"

    return prefix + suffix


def merge_usage(
    first: Optional[Dict[str, Any]],
    second: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Sum OpenAI token usage dictionaries across continuation hops."""
    if not first:
        return dict(second) if isinstance(second, dict) else None
    if not second:
        return dict(first)

    merged = dict(first)
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v1 = first.get(key)
        v2 = second.get(key)
        if isinstance(v1, int) or isinstance(v2, int):
            merged[key] = int(v1 or 0) + int(v2 or 0)
    return merged


class ConversationSessionStore:
    """Bounded in-memory conversation history for /q?sid=<id> multi-turn context."""

    def __init__(
        self,
        max_sessions: int = 200,
        max_messages_per_session: int = 24,
        ttl_seconds: float = 3600.0,
    ) -> None:
        self.max_sessions = max_sessions
        self.max_messages = max_messages_per_session
        self.ttl_seconds = ttl_seconds
        self._sessions: "OrderedDict[str, tuple[float, List[Dict[str, str]]]]" = OrderedDict()
        self._lock = Lock()

    def _evict_expired(self, now: float) -> None:
        expired = [
            sid for sid, (ts, _) in self._sessions.items() if now - ts > self.ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            item = self._sessions.get(session_id)
            if item is None:
                return []
            self._sessions.move_to_end(session_id)
            return list(item[1])

    def append_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            existing = list(self._sessions.get(session_id, (now, []))[1])
            existing.append({"role": "user", "content": user_text})
            existing.append({"role": "assistant", "content": assistant_text})
            if len(existing) > self.max_messages:
                existing = existing[-self.max_messages :]
            self._sessions[session_id] = (now, existing)
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None
