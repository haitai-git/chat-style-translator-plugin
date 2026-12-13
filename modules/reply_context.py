"""用会话内已观察到的真实消息解析回复链。"""

from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import count
from typing import Any


MAX_QUOTED_MESSAGES = 2
MAX_INCOMING_CHARS = 400
MAX_QUOTE_CHARS = 240


@dataclass(frozen=True, slots=True)
class ReplyContext:
    incoming: str = ""
    quotes: tuple[str, ...] = ()

    def search_text(self) -> str:
        return "\n".join(text for text in (self.incoming, *self.quotes) if text)


@dataclass(frozen=True, slots=True)
class ReplyMessage:
    group_id: str
    platform: str
    sender: str
    text: str
    quote_id: str
    quote_sender: str
    order: int = field(compare=False)


class ReplyContextCache:
    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._sequence = count()
        self._messages: OrderedDict[tuple[str, str], ReplyMessage | None] = OrderedDict()

    def remember(
        self, message: dict[str, Any], session_id: str, group_id: str, sender: str,
    ) -> None:
        message_id = str(message.get("message_id") or "").strip()
        if not message_id or message.get("is_command"):
            return
        segments = [item for item in message.get("raw_message") or [] if isinstance(item, dict)]
        replies = [item.get("data") for item in segments if item.get("type") == "reply"]
        quote = replies[0] if len(replies) == 1 and isinstance(replies[0], dict) else {}
        raw_text = "".join(
            part["data"] for part in segments
            if part.get("type") == "text" and isinstance(part.get("data"), str)
        )
        if replies or raw_text:
            text = raw_text
        else:
            text = str(message.get("processed_plain_text") or message.get("plain_text") or "")
        record = ReplyMessage(
            group_id=group_id,
            platform=str(message.get("platform") or "").strip().casefold(),
            sender=sender,
            text=text.strip()[:MAX_INCOMING_CHARS],
            quote_id=str(quote.get("target_message_id") or "").strip(),
            quote_sender=str(quote.get("target_message_sender_id") or "").strip(),
            order=next(self._sequence),
        )
        key = session_id, message_id
        if key in self._messages:
            if self._messages[key] != record:
                # 同一会话出现互相矛盾的同 ID 消息，放弃引用该 ID。
                self._messages[key] = None
            return
        self._messages[key] = record
        if len(self._messages) > self._limit:
            self._messages.popitem(last=False)

    def resolve(self, session_id: str, message_id: str, group_id: str) -> ReplyContext:
        current = self._messages.get((session_id, message_id))
        if current is None or current.group_id != group_id:
            return ReplyContext()
        incoming = current.text
        excerpts = []
        for _ in range(MAX_QUOTED_MESSAGES):
            previous = self._messages.get((session_id, current.quote_id))
            if (
                previous is None or previous.group_id != group_id or previous.platform != current.platform
                or previous.order >= current.order or (current.quote_sender and previous.sender != current.quote_sender)
            ):
                break
            if previous.text:
                excerpts.append(previous.text[:MAX_QUOTE_CHARS])
            current = previous
        return ReplyContext(incoming, tuple(excerpts))
