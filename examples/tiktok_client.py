"""TikTok LIVE client runner – executes in its own daemon thread."""

from __future__ import annotations

import queue
import time
from typing import Any

from TikTokLive import TikTokLiveClient
from TikTokLive.events import CommentEvent, ConnectEvent, DisconnectEvent, GiftEvent, JoinEvent


def run_tiktok_client(event_queue: "queue.Queue[tuple[str, Any]]", unique_id: str) -> None:
    """Connect to a TikTok LIVE stream and forward events to *event_queue*.

    Retries automatically after any exception.
    """
    client = TikTokLiveClient(unique_id=unique_id)

    @client.on(ConnectEvent)
    async def on_connect(_event: ConnectEvent) -> None:
        event_queue.put(("connected", unique_id))

    @client.on(DisconnectEvent)
    async def on_disconnect(_event: DisconnectEvent) -> None:
        event_queue.put(("disconnected", "Live disconnected"))

    @client.on(CommentEvent)
    async def on_comment(event: CommentEvent) -> None:
        user = getattr(event, "user", None)
        user_id = getattr(user, "unique_id", None) or "unknown"
        nickname = getattr(user, "nickname", None) or user_id
        comment = getattr(event, "comment", None) or ""
        event_queue.put(("comment", user_id, nickname, comment, "live"))

    @client.on(JoinEvent)
    async def on_join(event: JoinEvent) -> None:
        user = getattr(event, "user", None)
        user_id = getattr(user, "unique_id", None) or "unknown"
        nickname = getattr(user, "nickname", None) or user_id
        event_queue.put(("join", user_id, nickname))

    @client.on(GiftEvent)
    async def on_gift(event: GiftEvent) -> None:
        if event.streaking:
            return
        user = getattr(event, "user", None)
        user_id = getattr(user, "unique_id", None) or "unknown"
        nickname = getattr(user, "nickname", None) or user_id
        gift = getattr(event, "gift", None)
        gift_name = getattr(gift, "name", None) or getattr(event, "gift_name", None) or "Gift"
        repeat_count = getattr(event, "repeat_count", None) or getattr(event, "count", None) or 1
        gift_coin = (
            getattr(gift, "diamond_count", None)
            or getattr(gift, "diamondCount", None)
            or getattr(gift, "price", None)
            or getattr(gift, "gold_price", None)
            or getattr(gift, "goldPrice", None)
            or 0
        )
        try:
            coin_total = int(gift_coin) * int(repeat_count)
        except Exception:
            coin_total = 0
        event_queue.put(("gift", user_id, nickname, gift_name, repeat_count, coin_total))

    while True:
        try:
            client.run()
        except Exception as exc:
            event_queue.put(("disconnected", f"Connection error: {exc}. Retrying in 5s"))
            time.sleep(5)
        else:
            break
