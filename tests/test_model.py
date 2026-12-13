import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.filters import CommandObject
from aiohttp import web
from aiohttp.test_utils import TestServer

from telegram_bot.core.config import Settings
from telegram_bot.core.handlers import commands
from telegram_bot.core.services.bot_commands import build_bot_commands
from telegram_bot.core.services.claude import SessionManager
from telegram_bot.core.services.model_catalog import ModelCatalog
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


@pytest.fixture
def codex_home(tmp_path, monkeypatch):
    home = tmp_path / ".codex-bot"
    home.mkdir()
    monkeypatch.setattr("telegram_bot.core.services.providers._CODEX_BOT_HOME", home)
    monkeypatch.setattr("telegram_bot.core.services.providers._CODEX_HOME", tmp_path / ".codex")
    monkeypatch.delenv("TELEGRAM_CODEX_SHARED_HOME", raising=False)
    return home


@pytest.fixture
async def gateway(codex_home):
    requests = []
    rows = [{"id": "vendor/model-" + str(i)} for i in range(10)]

    async def models(request):
        requests.append((request.path, request.headers.get("Authorization")))
        return web.json_response({"data": rows})

    app = web.Application()
    app.router.add_get("/v1/models", models)
    async with TestServer(app) as server:
        (codex_home / "config.toml").write_text(
            'model_provider = "gateway"\n[model_providers.gateway]\n'
            f'base_url = "{server.make_url("/v1/")}"\nrequires_openai_auth = true\n'
        )
        (codex_home / "auth.json").write_text(json.dumps({"OPENAI_API_KEY": "test-key"}))
        yield ModelCatalog(), rows, requests


async def test_gateway_cache_and_refresh(gateway):
    catalog, rows, requests = gateway
    rows.extend([rows[0], {}, None, {"id": "--help"}, {"id": "bad name"}, {"id": "default"}])
    assert (await catalog.choices("claude")).source == "presets"
    assert not requests
    one, two = await asyncio.gather(catalog.choices("codex"), catalog.choices("codex"))
    assert one == two
    assert one.source == "gateway"
    assert len(one.ids) == 10
    assert requests == [("/v1/models", "Bearer test-key")]
    rows.clear()
    stale = await catalog.choices("codex", refresh=True)
    assert not stale.ids and stale.source == "unavailable"
    rows.append({"id": "new-model"})
    assert (await catalog.choices("codex", refresh=True)).ids == ("new-model",)


async def test_gateway_picker(runtime, gateway):
    catalog, rows, requests = gateway
    message = chat()
    long_id = "vendor/" + "m" * 70
    rows[-1] = {"id": long_id}
    await commands.handle_model_command(message, CommandObject(command="model"), *runtime, catalog)
    first = message.answer.await_args.kwargs["reply_markup"].inline_keyboard
    assert first[0][0].text == "vendor/model-0"

    async def click(button):
        query = MagicMock(message=message, data=button.callback_data, answer=AsyncMock())
        await commands.on_model_click(query, *runtime, catalog)
        return query

    await click(first[-3][-1])
    second = message.edit_text.await_args.kwargs["reply_markup"].inline_keyboard
    assert second[1][0].text == long_id
    assert len(second[1][0].callback_data.encode()) <= 64
    rows.reverse()
    await click(second[-1][0])
    assert len(requests) == 2
    assert runtime[0].get_topic(42).model == "legacy"
    await click(second[1][0])
    assert runtime[0].get_topic(42).models["codex"] == long_id
    rows.pop(0)
    await click(first[-1][0])
    stale = await click(second[1][0])
    assert stale.answer.await_args.kwargs["show_alert"]
    assert runtime[0].get_topic(42).models["codex"] == long_id


@pytest.mark.parametrize("status", [200, 302, 401, 500])
async def test_gateway_errors_are_redacted(status, caplog, codex_home):
    paths = []

    async def error(request):
        paths.append(request.path)
        return web.Response(status=status, text="private-error", headers={"Location": "/other"})

    app = web.Application()
    app.router.add_get("/{path:.*}", error)
    async with TestServer(app) as server:
        (codex_home / "config.toml").write_text(
            'model_provider = "gateway"\n[model_providers.gateway]\n'
            f'base_url = "{server.make_url("/")}"\n'
            'experimental_bearer_token = "fake-private-token"\n'
        )
        assert (await ModelCatalog().choices("codex")).source == "unavailable"
        assert paths == ["/v1/models"]
        assert "fake-private-token" not in caplog.text
        assert "private-error" not in caplog.text


async def test_active_profile_and_shared_home(gateway, codex_home, monkeypatch):
    catalog, _, requests = gateway
    shared = codex_home.parent / ".codex"
    shared.mkdir()
    base = (codex_home / "config.toml").read_text().split("base_url = ")[1].splitlines()[0]
    (shared / "config.toml").write_text(
        'profile = "work"\nmodel_provider = "other"\n[profiles.work]\n'
        'model_provider = "gateway"\n[model_providers.gateway]\n'
        f'base_url = {base}\nenv_key = "TEST_GATEWAY_KEY"\n'
    )
    monkeypatch.setenv("TELEGRAM_CODEX_SHARED_HOME", "1")
    monkeypatch.setenv("TEST_GATEWAY_KEY", "shared-key")
    assert (await catalog.choices("codex")).source == "gateway"
    assert requests == [("/v1/models", "Bearer shared-key")]


async def test_each_command_queries_and_failure_drops_old_buttons(runtime, gateway):
    catalog, rows, requests = gateway
    message = chat()
    for expected in ["first", "second", None]:
        rows[:] = [{"id": expected}] if expected else []
        await commands.handle_model_command(
            message, CommandObject(command="model"), *runtime, catalog
        )
        markup = message.answer.await_args.kwargs["reply_markup"]
        labels = [button.text for row in markup.inline_keyboard for button in row]
        if expected:
            assert labels[0] == expected
        else:
            assert len(labels) == 2  # default + retry
            assert "second" not in labels
    assert len(requests) == 3


async def test_picker_and_callback(runtime, gateway):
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
async def test_stale_or_forged_callback(runtime, data, codex_home):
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


async def effort(message, value, runtime):
    command = CommandObject(command="effort", args=value)
    await commands.handle_effort_command(message, command, *runtime)


async def test_effort_picker_and_persistence(runtime, tmp_path):
    config, tmux, _, _ = runtime
    assert route_slash_command("/effort max") == "bot"
    assert "effort" in {cmd.command for cmd in build_bot_commands("en")}
    message = chat()
    await effort(message, None, runtime)
    markup = message.answer.await_args.kwargs["reply_markup"]
    buttons = [b for row in markup.inline_keyboard for b in row]
    assert [b.callback_data for b in buttons] == [
        f"effort:{v}" for v in ("low", "medium", "high", "xhigh", "max", "default")
    ]
    callback = MagicMock(message=message, data="effort:high", answer=AsyncMock())
    await commands.on_effort_click(callback, *runtime)
    assert "high" in message.edit_text.await_args.args[0]
    reloaded = TopicConfig(str(tmp_path / "topic_config.json"), str(tmp_path))
    assert reloaded.get_codex_effort(7, 42) == "high"
    assert reloaded.get_codex_effort(8, 42) is None
    assert reloaded.get_codex_effort(7, 43) is None
    assert reloaded.get_codex_effort(7, None) is None
    assert config.get_topic(42).model == "legacy"
    callback.data = "effort:none"
    await commands.on_effort_click(callback, *runtime)
    assert config.get_codex_effort(7, 42) == "high"
    await effort(message, "default", runtime)
    assert config.get_codex_effort(7, 42) is None
    tmux.recycle.assert_not_awaited()


@pytest.mark.parametrize("session_id", [None, "existing"])
async def test_private_effort_reaches_codex_exec(runtime, session_id, monkeypatch):
    config, _, _, sessions = runtime
    monkeypatch.setattr(
        "telegram_bot.core.services.providers.CODEX_ADAPTER.binary", lambda: "codex"
    )
    monkeypatch.setattr("telegram_bot.core.services.claude.codex_process_env", lambda: {})
    monkeypatch.setattr(
        "telegram_bot.core.services.claude.discover_codex_mcp_server_names", lambda *a, **kw: set()
    )
    session = sessions._get_session((7, None))
    session.engine = "codex"
    session.session_id = session_id
    await effort(chat(None), "XHIGH", runtime)
    assert config.get_codex_effort(7, None) == "xhigh"
    argv = sessions._build_exec_command("test", session).argv
    assert argv[-1] == "-"
    index = argv.index('model_reasoning_effort="xhigh"')
    assert argv[index - 1] == "-c"
    await effort(chat(None), "default", runtime)
    assert not any(
        "model_reasoning_effort" in x for x in sessions._build_exec_command("test", session).argv
    )


async def test_effort_guards_and_tmux_restart(runtime):
    config, tmux, queue, sessions = runtime
    tmux.is_active.return_value = True
    tmux.get_provider_model.return_value = ("codex", "legacy")
    queue.is_busy.return_value = True
    await effort(chat(), "low", runtime)
    queue.is_busy.return_value = False
    await effort(chat(), "none", runtime)
    await effort(chat(None), "max", runtime)
    assert config.get_codex_effort(7, None) is None
    assert config.get_codex_effort(7, 42) is None
    tmux.recycle.assert_not_awaited()
    await effort(chat(), "max", runtime)
    await effort(chat(), "max", runtime)
    tmux.recycle.assert_awaited_once_with((7, 42), sessions, model_change=("codex", "legacy"))
    assert config.get_codex_effort(7, 42) == "max"


@pytest.mark.parametrize("provider", ["codex", "claude"])
async def test_tmux_launch_effort(runtime, tmp_path, monkeypatch, provider):
    config = runtime[0]
    assert await config.set_codex_effort(7, 42, "low")
    manager = TmuxManager(sessions_dir=tmp_path)
    manager.wire_live_buffer(bot=MagicMock(), topic_config=config)
    module = "telegram_bot.core.services.tmux_manager"
    monkeypatch.setattr(module + ".cleanup_tmux_runtime", MagicMock())
    monkeypatch.setattr(module + ".sanitized_tmux_environment", MagicMock(return_value={}))
    run = MagicMock(side_effect=RuntimeError("stop before real tmux launch"))
    monkeypatch.setattr(module + ".subprocess.run", run)
    with pytest.raises(RuntimeError, match="stop before real tmux launch"):
        await manager._spawn_tmux(
            name="test",
            session_dir=tmp_path,
            cwd=str(tmp_path),
            startup_cmd=["env", "-i", provider, "resume", "existing"],
            channel_key=(7, 42),
            provider=provider,
        )
    argv = run.call_args.args[0]
    if provider == "codex":
        assert argv[-2:] == ["-c", 'model_reasoning_effort="low"']
    else:
        assert not any("model_reasoning_effort" in x for x in argv)
