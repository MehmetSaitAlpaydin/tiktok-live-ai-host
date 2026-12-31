"""Bounded, persistent viewer memory for the live host."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any


class ViewerMemoryStore:
    """Keep recent viewer conversations and gift history in a local JSON file."""

    def __init__(
        self,
        path: Path,
        *,
        max_viewers: int = 2000,
        max_messages: int = 20,
        max_turns: int = 12,
    ) -> None:
        self.path = Path(path)
        self.max_viewers = max_viewers
        self.max_messages = max_messages
        self.max_turns = max_turns
        self._lock = threading.RLock()
        self._save_timer: threading.Timer | None = None
        self._data = self._load()

    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {"version": 1, "viewers": {}}
        if not isinstance(data, dict) or not isinstance(data.get("viewers"), dict):
            return {"version": 1, "viewers": {}}
        data["version"] = 1
        return data

    @staticmethod
    def _clean(value: Any, limit: int = 500) -> str:
        return " ".join(str(value or "").split())[:limit]

    def _viewer(self, user_id: str, user_name: str = "") -> dict[str, Any]:
        key = self._clean(user_id, 128) or "unknown"
        viewers = self._data.setdefault("viewers", {})
        viewer = viewers.setdefault(
            key,
            {
                "name": self._clean(user_name, 128) or key,
                "last_seen": 0.0,
                "gift_count": 0,
                "gift_coins": 0,
                "messages": [],
                "turns": [],
            },
        )
        if user_name:
            viewer["name"] = self._clean(user_name, 128)
        viewer["last_seen"] = time.time()
        return viewer

    def _save(self) -> None:
        viewers = self._data.get("viewers", {})
        if len(viewers) > self.max_viewers:
            oldest = sorted(
                viewers,
                key=lambda key: float(viewers[key].get("last_seen", 0.0)),
            )[: len(viewers) - self.max_viewers]
            for key in oldest:
                viewers.pop(key, None)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.path)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _schedule_save(self) -> None:
        if self._save_timer is not None and self._save_timer.is_alive():
            return
        self._save_timer = threading.Timer(1.0, self.flush)
        self._save_timer.daemon = True
        self._save_timer.start()

    def flush(self) -> None:
        with self._lock:
            if self._save_timer is not None:
                self._save_timer.cancel()
                self._save_timer = None
            self._save()

    def observe_chat(self, user_id: str, user_name: str, message: str) -> None:
        clean_message = self._clean(message)
        if not clean_message:
            return
        with self._lock:
            viewer = self._viewer(user_id, user_name)
            messages = viewer.setdefault("messages", [])
            messages.append({"text": clean_message, "at": time.time()})
            viewer["messages"] = messages[-self.max_messages :]
            self._schedule_save()

    def observe_reply(
        self,
        user_id: str,
        user_name: str,
        prompt: str,
        reply: str,
    ) -> None:
        clean_prompt = self._clean(prompt)
        clean_reply = self._clean(reply)
        if not clean_prompt or not clean_reply:
            return
        with self._lock:
            viewer = self._viewer(user_id, user_name)
            turns = viewer.setdefault("turns", [])
            turns.append(
                {"prompt": clean_prompt, "reply": clean_reply, "at": time.time()}
            )
            viewer["turns"] = turns[-self.max_turns :]
            self.flush()

    def observe_gift(
        self,
        user_id: str,
        user_name: str,
        gift_name: str,
        repeat_count: int,
        coin_total: int,
    ) -> None:
        with self._lock:
            viewer = self._viewer(user_id, user_name)
            viewer["gift_count"] = int(viewer.get("gift_count", 0)) + max(
                1, int(repeat_count)
            )
            viewer["gift_coins"] = int(viewer.get("gift_coins", 0)) + max(
                0, int(coin_total)
            )
            viewer["last_gift"] = self._clean(gift_name, 128) or "hediye"
            viewer["last_gift_at"] = time.time()
            self.flush()

    def profile(self, user_id: str) -> dict[str, Any]:
        with self._lock:
            viewer = self._data.get("viewers", {}).get(str(user_id), {})
            return json.loads(json.dumps(viewer, ensure_ascii=False)) if viewer else {}

    def is_returning_gifter(self, user_id: str) -> bool:
        return int(self.profile(user_id).get("gift_count", 0)) > 0

    def recent_turns(self, user_id: str, limit: int = 3) -> list[dict[str, str]]:
        turns = self.profile(user_id).get("turns", [])
        if not isinstance(turns, list):
            return []
        result = []
        for turn in turns[-max(0, limit) :]:
            if not isinstance(turn, dict):
                continue
            prompt = self._clean(turn.get("prompt"))
            reply = self._clean(turn.get("reply"))
            if prompt and reply:
                result.append({"prompt": prompt, "reply": reply})
        return result

    def recent_messages(self, user_id: str, limit: int = 5) -> list[str]:
        messages = self.profile(user_id).get("messages", [])
        if not isinstance(messages, list):
            return []
        result = []
        for message in messages[-max(0, limit) :]:
            if not isinstance(message, dict):
                continue
            text = self._clean(message.get("text"))
            if text:
                result.append(text)
        return result
