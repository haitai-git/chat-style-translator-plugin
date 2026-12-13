import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from test_plugin import run, sample_message
from test_regressions_0201 import GROUP, SESSION, make_env


def message(message_id, text, *, session_id=SESSION, sender="20002", target="", quote_sender=""):
    reply = {
        "target_message_id": target,
        "target_message_sender_id": quote_sender,
        "target_message_content": "适配器拼进去的错误引用",
    } if target else None
    result = sample_message(
        sender=sender, text=text, group_id=GROUP, reply=reply, session_id=session_id,
    )
    result["message_id"] = message_id
    if target:
        result["raw_message"].append({"type": "text", "data": text})
        result["processed_plain_text"] = f"[回复了某人的消息: {reply['target_message_content']}]{text}"
    return result


def test_only_anchored_quotes_reach_planner_while_new_messages_arrive(tmp_path: Path) -> None:
    bot = make_env(tmp_path, inject={"global_models": ["daily"]})
    started, resume = asyncio.Event(), asyncio.Event()

    async def generate(messages, **kwargs):
        prompt = messages[1]["content"]
        assert "也太抽象了" in prompt
        assert "鱼竿买成了晾衣杆" in prompt
        assert "谁在准备去钓鱼" in prompt
        assert "适配器拼进去的错误引用" not in prompt
        assert "之后聊了另外一件事" not in prompt
        assert "微调期间又来了一条" not in prompt
        started.set()
        await resume.wait()
        return {"success": True, "response": "确实有点离谱"}

    bot.ctx.llm.generate = AsyncMock(side_effect=generate)

    async def scenario() -> None:
        await bot._store.save_model({"model_id": "daily", "overall_style": "口语简短"})
        await bot._refresh_global_models()
        await bot.handle_message(message("first", "谁在准备去钓鱼"))
        await bot.handle_message(message("parent", "鱼竿买成了晾衣杆", target="first"))
        await bot.handle_message(message("anchor", "也太抽象了", target="parent", quote_sender="20002"))
        await bot.handle_message(message("late", "之后聊了另外一件事"))
        work = asyncio.create_task(bot.rewrite_style_response(
            session_id=SESSION, reply_message_id="anchor", response="这确实挺离谱",
        ))
        await asyncio.wait_for(started.wait(), timeout=1)
        await bot.handle_message(message("during", "微调期间又来了一条"))
        resume.set()
        result = await work
        assert result["modified_kwargs"]["response"] == "确实有点离谱"
        bot.ctx.llm.generate.assert_awaited_once()

    run(scenario())


@pytest.mark.parametrize("case", ["another_session", "arrived_late", "sender_conflict", "duplicate_id"])
def test_unverified_quoted_message_is_ignored(tmp_path: Path, case: str) -> None:
    bot = make_env(tmp_path)

    async def scenario() -> None:
        parent = message(
            "parent", "不应读取的原文",
            session_id="other" if case == "another_session" else SESSION,
        )
        if case != "arrived_late":
            await bot.handle_message(parent)
        await bot.handle_message(message(
            "anchor", "这条是来话", target="parent",
            quote_sender="20003" if case == "sender_conflict" else "20002",
        ))
        if case == "arrived_late":
            await bot.handle_message(parent)
        if case == "duplicate_id":
            await bot.handle_message(message("parent", "同一编号的另一段正文"))
        checked = bot._reply_context_cache.resolve(SESSION, "anchor", GROUP)
        assert checked.incoming == "这条是来话"
        assert checked.quotes == ()
        assert not bot._reply_context_cache.resolve(SESSION, "missing", GROUP).incoming

    run(scenario())
