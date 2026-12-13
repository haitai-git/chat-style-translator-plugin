import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from test_command_audit_0207 import OWNER, execute
from test_plugin import FakeAnalyzer, run
from test_regressions_0201 import GROUP, SESSION, make_env


@pytest.mark.parametrize("rebind", [False, True])
def test_analysis_discards_output_after_unbind(tmp_path: Path, rebind: bool) -> None:
    bot = make_env(tmp_path, owner={"qq": [OWNER]}, inject={"auto_enable_models": True})
    started, resume = asyncio.Event(), asyncio.Event()

    class WaitingAnalyzer(FakeAnalyzer):
        async def analyze_window(self, messages):
            started.set()
            await resume.wait()
            return await super().analyze_window(messages)

    bot._analyzer = WaitingAnalyzer()

    async def scenario():
        await bot._store.bind_group(GROUP)
        await bot._store.append_message(GROUP, {"id": "before", "text": "原绑定收集的消息"})
        task = asyncio.create_task(bot.run_analysis(GROUP))
        await asyncio.wait_for(started.wait(), 1)
        assert "已解绑" in await execute(bot, f"/风格解绑群 {GROUP}")
        if rebind:
            await bot._store.bind_group(GROUP)
            await bot._store.append_message(GROUP, {"id": "after", "text": "重新绑定后的消息"})
        resume.set()
        assert "分析已取消" in await task
        assert bot._store.list_model_ids() == []
        assert [item["id"] for item in bot._store.messages_for(GROUP)] == (["after"] if rebind else [])

    run(scenario())


@pytest.mark.parametrize("rebind", [False, True])
def test_backfill_does_not_write_to_removed_or_rebound_group(tmp_path: Path, rebind: bool) -> None:
    bot = make_env(tmp_path, owner={"qq": [OWNER]})
    started, resume = asyncio.Event(), asyncio.Event()

    async def fetch(*args):
        started.set()
        await resume.wait()
        return [{"id": "old", "text": "旧绑定拉取的消息"}]

    bot._fetch_group_history = AsyncMock(side_effect=fetch)

    async def scenario():
        await bot._store.bind_group(GROUP)
        task = asyncio.create_task(bot.run_backfill(GROUP, count=1))
        await asyncio.wait_for(started.wait(), 1)
        assert "已解绑" in await execute(bot, f"/风格解绑群 {GROUP}")
        if rebind:
            await bot._store.bind_group(GROUP)
            await bot._store.append_message(GROUP, {"id": "new", "text": "新群消息"})
        resume.set()
        assert "回填已取消" in await task
        assert [item["id"] for item in bot._store.messages_for(GROUP)] == (["new"] if rebind else [])

    run(scenario())


def test_analysis_only_clears_message_slice_it_used(tmp_path: Path) -> None:
    bot = make_env(tmp_path, collection={"max_messages": 5, "window_size": 5})
    bot._analyzer = FakeAnalyzer()

    async def scenario():
        await bot._store.bind_group(GROUP)
        for number in range(1, 8):
            await bot._store.append_message(GROUP, {"id": str(number), "ts": number, "text": f"样例{number}"})
        assert "分析完成" in await bot.run_analysis(GROUP)
        result = bot._store.list_models()[0]
        assert [item["text"] for item in result["scenes"][0]["statements"]] == [f"样例{i}" for i in range(3, 8)]
        assert [item["id"] for item in bot._store.messages_for(GROUP)] == ["1", "2"]

    run(scenario())


@pytest.mark.parametrize(
    ("draft", "candidate", "accepted"),
    [
        ("我挺喜欢这个配色的", "我挺讨厌这个配色的", False),
        ("我赞成先做第一个方案", "我反对先做第一个方案", False),
        ("我挺喜欢这个配色的", "我还挺中意这个配色的", True),
    ],
)
def test_rewrite_checks_opinion_without_an_extra_model_call(
    tmp_path: Path, draft: str, candidate: str, accepted: bool,
) -> None:
    bot = make_env(tmp_path, inject={"global_models": ["daily"], "rewrite_strength": 5})
    bot.ctx.llm.generate = AsyncMock(return_value={"success": True, "response": candidate})

    async def scenario():
        await bot._store.save_model({"model_id": "daily", "overall_style": "短句，措辞自然"})
        await bot._refresh_global_models()
        outcome = await bot.rewrite_style_response(response=draft, session_id=SESSION)
        assert outcome.get("modified_kwargs", {}).get("response", draft) == (candidate if accepted else draft)
        bot.ctx.llm.generate.assert_awaited_once()

    run(scenario())


def test_blacklist_runs_after_emoji_removal(tmp_path: Path) -> None:
    bot = make_env(tmp_path, inject={"global_models": ["daily"], "block_emoji": True},
                   pre_rewrite_blacklist={"enabled": True, "items": ["禁词"]})
    bot.ctx.llm.generate = AsyncMock(return_value={"success": True, "response": "先把这段禁😀词处理完再继续吧"})

    async def scenario():
        await bot._store.save_model({"model_id": "daily", "overall_style": "短句，措辞自然"})
        await bot._refresh_global_models()
        outcome = await bot.rewrite_style_response(response="先把这段处理完再继续", session_id=SESSION)
        assert outcome["modified_kwargs"]["response"] == "先把这段处理完再继续吧"

    run(scenario())


def test_blacklist_remains_available_when_style_is_disabled(tmp_path: Path) -> None:
    bot = make_env(tmp_path, inject={"enabled": False, "global_models": ["daily"]},
                   pre_rewrite_blacklist={"enabled": True, "items": ["禁词"]})
    bot.ctx.llm.generate = AsyncMock()

    async def scenario():
        await bot._store.save_model({"model_id": "daily", "overall_style": "短句，措辞自然"})
        await bot._refresh_global_models()
        outcome = await bot.rewrite_style_response(response="先把禁词处理完再继续", session_id=SESSION)
        assert outcome["modified_kwargs"]["response"] == "先把处理完再继续"
        outcome = await bot.rewrite_style_response(response="禁词", session_id=SESSION)
        assert outcome["action"] == "abort"
        bot.ctx.llm.generate.assert_not_awaited()

    run(scenario())
