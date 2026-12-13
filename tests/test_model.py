import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.filters import CommandObject

from telegram_bot.core.config import Settings
from telegram_bot.core.handlers import commands
from telegram_bot.core.services.bot_commands import build_bot_commands
from telegram_bot.core.services.claude import SessionManager
from telegram_bot.core.services.tmux_manager import TmuxManager
from telegram_bot.core.services.tmux_state import TmuxSessionState
from telegram_bot.core.services.topic_config import TopicConfig
from telegram_bot.core.tui.routing import route_slash_command


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    path = tmp_path / "topic_config.json"
    topic = {"engine": "codex", "models": {"claude": "opus"}, "model": "legacy"}
    path.write_text(json.dumps({"topics": {"42": topic}}), encoding="utf-8")
    config = TopicConfig(str(path), str(tmp_path))
    settings = Settings(_env_file=None, telegram_bot_token="test", project_root=str(tmp_path))
    monkeypatch.setattr("telegram_bot.core.services.claude.choose_available_engine", lambda e: e)
    sessions = SessionManager(settings, config)
    tmux = MagicMock()
    tmux.is_processing.return_value = tmux.is_active.return_value = False
    tmux.recycle = AsyncMock(return_value=True)
    queue = MagicMock()
    queue.is_busy.return_value = False
    return config, tmux, queue, sessions


def chat(thread=42):
    message = MagicMock(message_thread_id=thread, answer=AsyncMock(), edit_text=AsyncMock())
    message.chat.id = 7
    return message


async def send(message, args, runtime):
    command = CommandObject(command="model", args=args)
    await commands.handle_model_command(message, command, *runtime)


async def test_picker_and_callback(runtime):
    assert route_slash_command("/model opus") == "bot"
    assert route_slash_command("/compact") == "tui"
    assert "model" in {item.command for item in build_bot_commands("en")}
    message = chat()
    await send(message, None, runtime)
    assert "legacy" in message.answer.await_args.args[0]
    markup = message.answer.await_args.kwargs["reply_markup"]
    button = markup.inline_keyboard[0][0]
    callback = MagicMock(message=message, data=button.callback_data, answer=AsyncMock())
    await commands.on_model_click(callback, *runtime)
    assert runtime[0].get_topic(42).models == {"claude": "opus", "codex": button.text}
    assert button.text in message.edit_text.await_args.args[0]
    await send(message, "default", runtime)
    topic = runtime[0].get_topic(42)
    assert topic.models == {"claude": "opus"}
    assert topic.model is None


async def test_private_model_reaches_next_prompt(runtime, tmp_path, monkeypatch):
    config, _, _, sessions = runtime
    message = chat(None)
    session = sessions._get_session((7, None))
    session.session_id = "same-session"
    await send(message, "custom-model", runtime)
    monkeypatch.setattr("telegram_bot.core.services.claude.claude_binary", lambda: "claude")
    argv = sessions._build_exec_command("test", sessions._get_session((7, None))).argv
    assert argv[argv.index("--model") + 1] == "custom-model"
    assert "same-session" in argv
    assert config.get_chat_model(8, "claude") is None
    reloaded = TopicConfig(str(tmp_path / "topic_config.json"), str(tmp_path))
    assert reloaded.get_chat_model(7, "claude") == "custom-model"
    await send(message, "default", runtime)
    assert sessions._get_session((7, None)).model is None


@pytest.mark.parametrize("value", ["bad name", "--help", "a" * 81, "<tag>"])
async def test_invalid_name(runtime, value):
    await send(chat(), value, runtime)
    assert runtime[0].get_topic(42).model == "legacy"


@pytest.mark.parametrize("data", ["model:claude:opus", "model:codex:unknown"])
async def test_stale_or_forged_callback(runtime, data):
    callback = MagicMock(message=chat(), data=data, answer=AsyncMock())
    await commands.on_model_click(callback, *runtime)
    assert callback.answer.await_args.kwargs["show_alert"]
    assert runtime[0].get_topic(42).model == "legacy"


async def test_tmux_switch_only_when_idle(runtime):
    config, tmux, queue, sessions = runtime
    tmux.is_active.return_value = True
    tmux.get_provider_model.return_value = ("codex", "legacy")
    queue.is_busy.return_value = True
    await send(chat(), "next-model", runtime)
    assert config.get_topic(42).model == "legacy"
    tmux.recycle.assert_not_awaited()
    queue.is_busy.return_value = False
    await send(chat(), "next-model", runtime)
    tmux.recycle.assert_awaited_once_with((7, 42), sessions, model_change=("codex", "next-model"))
    assert sessions._get_session((7, 42)).model == "next-model"


@pytest.mark.parametrize("model", ["next-model", None])
async def test_tmux_resume_uses_new_model(runtime, tmp_path, monkeypatch, model):
    _, tmux, _, sessions = runtime
    key = (7, 42)
    state = TmuxSessionState(
        "test",
        str(tmp_path),
        "same-session",
        "free",
        str(tmp_path),
        "",
        7,
        provider="codex",
        model="legacy",
    )
    tmux._sessions = {key: state}
    tmux._get_channel_lock.return_value = asyncio.Lock()
    tmux._cancel_events = {}
    tmux.close_buffer = AsyncMock()
    tmux._ensure_runtime_mcp_config.return_value = None
    tmux._spawn_tmux = AsyncMock()
    tmux._transcript_path_for_state.return_value = None
    tmux._commit_state = TmuxManager._commit_state
    monkeypatch.setattr(
        "telegram_bot.core.services.providers.CODEX_ADAPTER.binary", lambda: "codex"
    )
    monkeypatch.setattr("telegram_bot.core.services.providers._codex_tui_prefix", list)
    monkeypatch.setattr("telegram_bot.core.services.providers._use_codex_bot_home", lambda: False)
    monkeypatch.setattr(
        "telegram_bot.core.services.providers.discover_codex_mcp_server_names",
        lambda *a, **kw: set(),
    )
    assert await TmuxManager.recycle(tmux, key, sessions, model_change=("codex", model))
    argv = tmux._spawn_tmux.await_args.kwargs["startup_cmd"]
    assert "resume" in argv and "same-session" in argv
    assert state.model == model
    if model:
        assert argv[argv.index("--model") + 1] == model
    else:
        assert "--model" not in argv
