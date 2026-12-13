from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from chat_style_translator_plugin.modules.reply_context import ReplyContext
from chat_style_translator_plugin.modules.reply_style import adjust_strength, preserves_experiences
from test_plugin import run, sample_message
from test_regressions_0201 import GROUP, SESSION, make_env
from test_reply_context import message


async def setup_model(bot, *outputs: str) -> None:
    await bot._store.save_model({"model_id": "daily", "overall_style": "简短随意"})
    bot._global_models = ["daily"]
    bot.ctx.llm.generate = AsyncMock(side_effect=[{"success": True, "response": text} for text in outputs])


def test_replayed_send_receipt_is_not_another_catchphrase(tmp_path: Path) -> None:
    bot = make_env(tmp_path, inject={"catchphrase_threshold": 2})
    sent = message("first", "笑死，怎么回事")

    async def scenario():
        await bot.observe_sent_phrases(sent, sent=True)
        await bot.observe_sent_phrases(dict(sent), sent=True)
        assert bot._catchphrases.frequent((SESSION, GROUP), 2) == ()
        await bot.observe_sent_phrases(dict(sent, message_id="another"), sent=True)
        assert bot._catchphrases.frequent((SESSION, GROUP), 2) == ("笑死",)

    run(scenario())


def test_limit_uses_only_successful_text_in_this_group_and_rolls_off(tmp_path: Path) -> None:
    bot = make_env(tmp_path, inject={"catchphrase_threshold": 2, "extra_catchphrases": "牛的，包的"})
    draft = "这场打得真漂亮"
    candidate = "包的，这场打得真漂亮"
    sent = sample_message(group_id=GROUP, text="包的包的")

    async def scenario():
        await setup_model(bot, candidate, candidate, candidate)
        await bot.observe_sent_phrases(sent, sent=False)
        await bot.observe_sent_phrases(dict(sent, is_command=True), sent=True)
        await bot.observe_sent_phrases(dict(sent, session_id="other"), sent=True)
        await bot.observe_sent_phrases(sample_message(group_id="30003", text="包的"), sent=True)
        await bot.observe_sent_phrases(sample_message(group_id="", text="包的"), sent=True)
        await bot.observe_sent_phrases(dict(sent, message_id="with-quote", raw_message=[
            {"type": "reply", "data": {"target_message_content": "包的"}},
            {"type": "text", "data": "今天打得好"},
        ]), sent=True)
        await bot.observe_sent_phrases(sent, sent=True)
        first = await bot.rewrite_style_response(response=draft, session_id=SESSION)
        assert first["modified_kwargs"]["response"] == candidate
        await bot.observe_sent_phrases(dict(sent, message_id="second", processed_plain_text=candidate), sent=True)
        second = await bot.rewrite_style_response(response=draft, session_id=SESSION)
        assert second == {"action": "continue"}
        assert "包的" in bot.ctx.llm.generate.await_args.args[0][0]["content"]
        assert "高频口头禅" in (await bot.get_config_widget_state())["reply_preview"].text
        for index in range(19):
            await bot.observe_sent_phrases(dict(sent, message_id=str(index), processed_plain_text="换个话题"), sent=True)
        third = await bot.rewrite_style_response(response=draft, session_id=SESSION)
        assert third["modified_kwargs"]["response"] == candidate
        assert bot.ctx.llm.generate.await_count == 3

    run(scenario())


def test_catchphrase_toggle_and_blacklist_fallback(tmp_path: Path) -> None:
    bot = make_env(
        tmp_path, inject={"catchphrase_threshold": 1},
        pre_rewrite_blacklist={"enabled": True, "items": ["禁词"]},
    )
    draft = "禁词事情就这么定了"
    candidate = "笑死，事情就这么定了"

    async def scenario():
        await setup_model(bot, candidate, candidate)
        sent = sample_message(group_id=GROUP, text="不是，哥们，笑死我了")
        await bot.observe_sent_phrases(sent, sent=True)
        result = await bot.rewrite_style_response(response=draft, session_id=SESSION)
        assert result["modified_kwargs"]["response"] == "事情就这么定了"
        assert "不是哥们" in bot.ctx.llm.generate.await_args.args[0][0]["content"]
        assert "高频口头禅" in bot._last_rewrite_trace["reason"]
        bot.set_plugin_config({"plugin": {"config_version": "1.0.4"}, "inject": {"limit_catchphrases": False}})
        bot._sync_config()
        await bot.observe_sent_phrases(sent, sent=True)
        assert bot._catchphrases is None
        result = await bot.rewrite_style_response(response="事情就这么定了", session_id=SESSION)
        assert result["modified_kwargs"]["response"] == candidate
        assert "近期已用得较多" not in bot.ctx.llm.generate.await_args.args[0][0]["content"]

    run(scenario())


@pytest.mark.parametrize(("base", "text", "expected"), [
    (0, "笑死哈哈哈", 0),
    (95, "你行你上", 100),
    (65, "请问怎么解决报错哈哈", 35),
    (5, "我是真心求助", 1),
    (65, "晚饭吃什么", 65),
])
def test_strength_bounds_and_priority(base, text, expected):
    assert adjust_strength(base, ReplyContext(text), "我来看看")[0] == expected


@pytest.mark.parametrize("enabled", [True, False])
def test_adjustment_is_anchored_to_reply_chain_and_never_changes_setting(tmp_path: Path, enabled: bool) -> None:
    bot = make_env(tmp_path, inject={"adaptive_strength": enabled, "rewrite_strength": 65})

    async def scenario():
        await setup_model(bot, "那我先试试看", "那我先试试看")
        await bot.handle_message(message("joke", "哈哈哈你行你上"))
        await bot.handle_message(message("serious", "求助，程序又报错了"))
        await bot.handle_message(message("followup", "我也绷不住了", target="serious"))
        for anchor, expected, degree in (("joke", 80, "较强"), ("followup", 35, "轻度")):
            await bot.rewrite_style_response(session_id=SESSION, reply_message_id=anchor, response="我先试试看")
            prompt = bot.ctx.llm.generate.await_args.args[0][0]["content"]
            preview = (await bot.get_config_widget_state())["reply_preview"].text
            if enabled:
                assert f"本次微调强度：{degree}" in prompt and f"{expected}/100" in prompt
                assert f"65 → {expected}" in preview
            else:
                assert "本次微调强度：较强" in prompt and "→" not in preview
            assert bot.config.inject.rewrite_strength == 65
        assert bot.ctx.llm.generate.await_count == 2

    run(scenario())


@pytest.mark.parametrize(("draft", "candidate"), [
    ("你怎么还玩这游戏", "你上次也是，怎么还玩这游戏"),
    ("说好今天一起开黑", "之前你就说过要一起开黑"),
    ("上次，我玩的是辅助", "上次，你玩的是辅助"),
    ("你上次玩的是辅助", "你上次玩的是射手"),
    ("你看这个游戏好玩不", "我记得你说过这个游戏好玩"),
    ("@小明 一起开黑吗", "@小红 一起开黑吗"),
    ("他还在打游戏", "你还在打游戏"),
    ("我告诉他能玩", "他告诉我能玩"),
])
def test_protect_old_events_and_recipients(draft, candidate):
    assert not preserves_experiences(draft, candidate)


def test_preserves_actual_past_and_allows_movement():
    assert preserves_experiences("你上次玩的是辅助", "你上次玩的是辅助啊！")
    assert preserves_experiences("就一起过去吧", "那就一起过去吧")
    assert preserves_experiences("等我发过去", "等我发过去吧")


@pytest.mark.parametrize(("original", "rewritten"), [
    ("这游戏挺好玩的", "咱俩前两天玩这游戏挺好玩的"),
    ("你玩这个挺厉害的", "你上个赛季玩这个挺厉害的"),
    ("怎么又来玩这游戏了", "刚刚才说完怎么又来玩这游戏了"),
    ("我带他打游戏", "你让我带她打游戏"),
    ("你帮我看看配置", "你让他帮你看看配置"),
])
def test_guard_rejects_new_memories_and_changed_people(original, rewritten):
    assert not preserves_experiences(original, rewritten)


@pytest.mark.parametrize(("original", "rewritten"), [
    ("一起去过生日", "那就一起去过生日"),
    ("我准备回老家去过年", "我打算回老家去过年"),
    ("我帮你看一下", "帮你瞅一眼"),
])
def test_guard_allows_normal_future_plans_and_subject_omission(original, rewritten):
    assert preserves_experiences(original, rewritten)


def test_verified_joke_in_quote_and_serious_override():
    context = ReplyContext("就这么说", ("哈哈哈你行你上",))
    assert adjust_strength(65, context, "那我试试")[0] == 80
    assert adjust_strength(65, context, "说正事，你看下报错")[0] == 35
    assert adjust_strength(65, ReplyContext("不要开玩笑，我认真的"), "哈哈哈")[0] == 35


@pytest.mark.parametrize("with_model", [True, False])
@pytest.mark.parametrize(("candidate", "expected"), [
    ("笑死，这场打得真漂亮", "这场打得真漂亮"),
    ("这场打得真漂亮😀啊", "这场打得真漂亮啊"),
    ("这场禁😀词打得真漂亮", "这场打得真漂亮"),
])
def test_semantic_fix_checks_the_final_text(tmp_path: Path, with_model, candidate, expected):
    bot = make_env(
        tmp_path, inject={"catchphrase_threshold": 1, "block_emoji": True},
        pre_rewrite_blacklist={"enabled": True, "items": ["禁词"], "semantic_match": True},
    )

    async def scenario():
        output = "[[SEMANTIC_BLACKLIST]]\n" + candidate if with_model else candidate
        await setup_model(bot, output)
        if not with_model:
            bot._global_models.clear()
        await bot.observe_sent_phrases(sample_message(group_id=GROUP, text="笑死我了"), sent=True)
        result = await bot.rewrite_style_response(response="禁词这场打得真漂亮", session_id=SESSION)
        assert result["modified_kwargs"]["response"] == expected
        assert not bot._rewrite_results
        bot.ctx.llm.generate.assert_awaited_once()

    run(scenario())


@pytest.mark.parametrize("enabled", [True, False])
def test_past_invention_is_rejected_on_style_and_semantic_paths(tmp_path: Path, enabled: bool) -> None:
    bot = make_env(
        tmp_path, inject={"enabled": enabled},
        pre_rewrite_blacklist={"enabled": True, "items": ["禁词"], "semantic_match": True},
    )

    async def scenario():
        await setup_model(bot, "你上次也玩这个游戏")
        result = await bot.rewrite_style_response(response="禁词你还玩这个游戏", session_id=SESSION)
        assert result["modified_kwargs"]["response"] == "你还玩这个游戏"
        bot.ctx.llm.generate.assert_awaited_once()

    run(scenario())
