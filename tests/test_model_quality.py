import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

from chat_style_translator_plugin.modules import storage
from chat_style_translator_plugin.modules.storage import StyleStore
from chat_style_translator_plugin.modules.style_profile import build_model_profile
from test_command_audit_0207 import execute
from test_plugin import run
from test_regressions_0201 import GROUP, SESSION, make_env
from test_reply_context import message
from test_retrieval_0206 import DINNER


def test_replayed_live_message_does_not_repeat_backfill_or_trigger_analysis(tmp_path: Path) -> None:
    bot = make_env(tmp_path, collection={"auto_analyze_count": 2})
    bot._trigger_auto_analyze = AsyncMock()

    async def scenario():
        await bot._store.bind_group(GROUP)
        await bot._store.merge_history(GROUP, [{"id": "original", "text": "来一把", "sender_id": "20002"}])
        await bot.handle_message(message("original", "来一把"))
        assert bot._store.message_count(GROUP) == 1
        bot._trigger_auto_analyze.assert_not_awaited()
        await bot.handle_message(message("second", "来一把"))
        await bot.handle_message(message("second", "来一把"))
        assert bot._store.message_count(GROUP) == 2
        bot._trigger_auto_analyze.assert_awaited_once()

    run(scenario())


def test_empty_scene_does_not_trigger_a_rewrite_based_on_model_name(tmp_path: Path) -> None:
    bot = make_env(tmp_path, inject={"reference_mode": "按场景"})
    bot.ctx.llm.generate = AsyncMock()

    async def scenario():
        await bot._store.save_model({"model_id": "empty", "scenes": [{"name": "今天吃饭"}]})
        bot._global_models = ["empty"]
        result = await bot.rewrite_style_response(response="今天吃饭了么", session_id=SESSION)
        bot.ctx.llm.generate.assert_not_awaited()
        assert result == {"action": "continue"}
        assert not bot._rewrite_results

    run(scenario())


def test_quality_rebuilds_old_profile_once_and_counts_real_examples(tmp_path: Path) -> None:
    bot = make_env(tmp_path)

    async def scenario():
        store = bot._store
        model = {
            "model_id": "daily", "name": "闲聊",
            "members": [{"user_id": "10001"}, {"user_id": "10003"}, {"user_id": "10003"}],
            "scenes": [
                {"name": "场景甲", "statements": [
                    {"text": "开一局吧！", "speaker": "10001"}, {"text": "开一局吧", "speaker": "10002"},
                    {"text": "[图片]"}, {"text": "https://example.com"}, {"text": "/风格帮助"}, {"text": "😀"},
                ]},
                {"name": "场景乙", "statements": [
                    {"text": "吃完就来", "speaker": "10001"}, {"text": "先看电影", "speaker": "U1"},
                ]},
            ],
        }
        await store.save_model(model)
        store._profiles.replace(
            store._profile_key("daily"), json.dumps(store.model_revision("daily")),
            {"scene_count": 2, "statement_count": 8}, model,
        )
        bot._store = StyleStore(tmp_path)
        text = (await bot.get_config_widget_state())["model_quality"].text
        assert "2 个场景 · 有效语句 3 条（去重后） · 重复率 25.0% · 覆盖 3 人" in text
        assert "10001" not in text and "开一局" not in text
        assert "场景命中率　暂无样本" in text
        with patch.object(storage, "_read_json", side_effect=AssertionError("reopened model")):
            assert (await bot.get_config_widget_state())["model_quality"].text == text
        detail = await execute(bot, "/风格详情 daily", is_local_operator=True)
        assert "重复率 25.0%" in detail
        await bot._store.save_model({"model_id": "daily", "scenes": []})
        refreshed = (await bot.get_config_widget_state())["model_quality"].text
        assert "0 个场景" in refreshed and "重复率 暂无样本" in refreshed

    run(scenario())


def test_quality_displays_model_name_and_current_json_size(tmp_path: Path) -> None:
    bot = make_env(tmp_path)
    store = bot._store
    store.model_dir.mkdir(parents=True, exist_ok=True)
    path = store.model_dir / "3.json"

    async def scenario():
        for name, display, length, size in [
            ("3", "3", 80, "80 B"),
            ("", "3", 1024, "1 KB"),
            ("一二三四五六七八九十甲乙", "一二三四五六七八九十甲乙", 1536, "1.5 KB"),
            ("一二三四五六七八九十甲乙丙丁", "一二三四五六七八九十甲乙...", 1024**2, "1 MB"),
        ]:
            data = json.dumps({"model_id": "3", "name": name, "scenes": []}, ensure_ascii=False).encode()
            path.write_bytes(data.ljust(length))
            line = (await bot.get_config_widget_state())["model_quality"].text.splitlines()[-1]
            assert line.startswith(f"【模型：{display}】　0 个场景")
            assert line.endswith(f"覆盖 0 人 · {size}")
            assert store.get_model_profile("3")["name"] == name

    run(scenario())


def test_recent_rates_exclude_skips_and_distinguish_random_fallback(tmp_path: Path) -> None:
    bot = make_env(tmp_path, inject={"reference_mode": "按场景"})
    bot.ctx.llm.generate = AsyncMock(side_effect=[
        {"success": True, "response": "今天我们去吃火锅吧"},
        {"success": True, "response": "[[KEEP_ORIGINAL]]"},
        {"success": False},
    ])

    async def scenario():
        await bot._store.save_model({"model_id": "daily", "scenes": [DINNER]})
        bot._global_models = ["daily"]
        await bot.handle_message(message("match", "线下聚餐吃哪家"))
        await bot.handle_message(message("miss", "需要些颜料"))
        await bot.rewrite_style_response(response="嗯", session_id=SESSION)
        await bot.rewrite_style_response(
            response="今天我们去吃火锅", session_id=SESSION, reply_message_id="match",
        )
        await bot.rewrite_style_response(
            response="行我去画张图", session_id=SESSION, reply_message_id="miss",
        )
        text = (await bot.get_config_widget_state())["model_quality"].text
        assert "场景命中率　50.0%（1/2）" in text and "微调成功率　50.0%（1/2）" in text
        bot.set_plugin_config({"plugin": {"config_version": "1.0.4"}, "inject": {"reference_mode": "整体风格"}})
        bot._sync_config()
        await bot.rewrite_style_response(response="我们先去看看", session_id=SESSION)
        text = (await bot.get_config_widget_state())["model_quality"].text
        assert "场景命中率　50.0%（1/2）" in text and "微调成功率　33.3%（1/3）" in text
        assert bot.ctx.llm.generate.await_count == 3

    run(scenario())


def test_quality_deduplicates_padded_endings_and_uses_available_sender_id():
    profile = build_model_profile({"scenes": [{"statements": [
        {"text": "来一把", "speaker": "10001"},
        {"text": "来一把 ？", "speaker": "U2", "sender_id": "10002"},
        {"text": "来一把！", "speaker": "10001"},
    ]}]})
    assert (profile["unique_count"], profile["speaker_count"]) == (1, 2)


def test_incomplete_cached_metrics_are_rebuilt(tmp_path: Path) -> None:
    bot = make_env(tmp_path)

    async def scenario():
        store = bot._store
        model = {"model_id": "daily", "scenes": [DINNER]}
        await store.save_model(model)
        store._profiles.replace(
            store._profile_key("daily"), json.dumps(store.model_revision("daily")),
            {"unique_count": 10, "valid_count": 1, "scene_count": 1}, model,
        )
        assert "有效语句 1 条" in (await bot.get_config_widget_state())["model_quality"].text

    run(scenario())


def test_long_overall_summaries_share_budget_without_disappearing(tmp_path: Path) -> None:
    bot = make_env(tmp_path, inject={"max_chars": 2500})

    async def scenario():
        for key in ("甲", "乙"):
            await bot._store.save_model({"model_id": key, "name": key, "style_summary": key + "短句" * 900})
        models = bot._get_search_models(["甲", "乙"])
        reference, ids = bot._overall_rewrite_reference(models)
        assert len(reference) <= 2500 and ids == ["甲", "乙"]
        assert all(f"整体风格摘要：{key}短句" in reference for key in ids)
        assert reference.count("短句") > 1000

    run(scenario())


def test_unusable_scene_is_not_a_hit_and_does_not_hide_other_styles(tmp_path: Path) -> None:
    bot = make_env(tmp_path, inject={"reference_mode": "按场景"})
    bot.ctx.llm.generate = AsyncMock(return_value={"success": True, "response": "好，那就晚点再说"})

    async def scenario():
        await bot._store.save_model({"model_id": "daily", "scenes": [
            {"name": "排位组队", "statements": [{"text": "[图片]"}]},
            DINNER,
        ]})
        bot._global_models = ["daily"]
        await bot.handle_message(message("anchor", "排位组队"))
        await bot.rewrite_style_response(response="我们晚点再说", session_id=SESSION, reply_message_id="anchor")
        prompt = bot.ctx.llm.generate.await_args.args[0][1]["content"]
        assert "【场景：排位组队】" not in prompt and DINNER["style"] in prompt
        assert "场景命中率　0.0%（0/1）" in (await bot.get_config_widget_state())["model_quality"].text

    run(scenario())


def test_malformed_import_does_not_break_other_models(tmp_path: Path) -> None:
    bot = make_env(tmp_path, inject={"reference_mode": "按场景", "auto_enable_models": True})
    bot.ctx.llm.generate = AsyncMock(return_value={"success": True, "response": "我们晚点再说吧"})

    async def scenario():
        await bot._store.save_model({"model_id": "daily", "scenes": [DINNER]})
        for index, scenes in enumerate((42, [{"name": "无效", "statements": 1}])):
            path = bot._store.model_dir / f"broken{index}.json"
            path.write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
        await bot.rewrite_style_response(response="我们晚点再说", session_id=SESSION)
        assert DINNER["style"] in bot.ctx.llm.generate.await_args.args[0][1]["content"]

    run(scenario())
