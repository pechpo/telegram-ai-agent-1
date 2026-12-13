"""Core keyboard layouts — topic and stream mode controls."""

from __future__ import annotations

from hashlib import sha256

from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

from telegram_bot.core.messages import t
from telegram_bot.core.services.model_catalog import ModelList
from telegram_bot.core.services.resume_listing import SessionEntry
from telegram_bot.core.services.topic_config import CODEX_EFFORTS

RESUME_PAGE_SIZE = 9
_RESUME_BUTTONS_PER_ROW = 3
_TELEGRAM_BUTTON_TEXT_LIMIT = 64


def topic_keyboard() -> ReplyKeyboardMarkup:
    """Reply keyboard with new chat, cancel, and a TUI-snapshot shortcut.
    The TUI button sends the i18n text `t("ui.btn_tui")` (e.g. "TUI 🖥");
    `handle_tui_button` in `handlers/tail.py` listens for that exact text
    and forwards to `handle_tail_command`, so the user gets the same
    `/tui` snapshot with one keyboard tap instead of typing the slash
    command."""
    return ReplyKeyboardMarkup(
        keyboard=[
            [
                KeyboardButton(text=t("ui.btn_new_chat")),
                KeyboardButton(text=t("ui.btn_cancel")),
                KeyboardButton(text=t("ui.btn_tui")),
            ],
        ],
        is_persistent=True,
        resize_keyboard=True,
    )


def stream_mode_keyboard(current: str | None = None) -> InlineKeyboardMarkup:
    """Three-button picker for per-topic stream_mode.

    Marks the currently active mode with ✅ so the user can see what's on
    without reading the caption twice.
    """

    def _label(mode: str, text: str) -> str:
        return f"✅ {text}" if current == mode else text

    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=_label("verbose", "📜 verbose"),
                    callback_data="stream_mode:verbose",
                ),
                InlineKeyboardButton(
                    text=_label("live", "🔄 live"),
                    callback_data="stream_mode:live",
                ),
                InlineKeyboardButton(
                    text=_label("minimal", "🤫 minimal"),
                    callback_data="stream_mode:minimal",
                ),
            ],
        ],
    )


def exec_mode_keyboard(current: str | None = None) -> InlineKeyboardMarkup:
    """Two-button picker for per-topic exec_mode.

    Marks the currently active mode with ✅ so the user can see what's on
    without reading the caption twice.
    """

    def _label(mode: str, text: str) -> str:
        return f"✅ {text}" if current == mode else text

    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=_label("subprocess", t("ui.exec_mode_label_subprocess")),
                    callback_data="exec_mode:subprocess",
                ),
                InlineKeyboardButton(
                    text=_label("tmux", t("ui.exec_mode_label_tmux")),
                    callback_data="exec_mode:tmux",
                ),
            ],
        ],
    )


def engine_keyboard(current_engine: str | None = None) -> InlineKeyboardMarkup:
    """Two-button picker for provider engine."""

    def _engine_label(engine: str, text: str) -> str:
        return f"✅ {text}" if current_engine == engine else text

    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=_engine_label("claude", "Claude Code"),
                    callback_data="engine:claude",
                ),
                InlineKeyboardButton(
                    text=_engine_label("codex", "Codex"),
                    callback_data="engine:codex",
                ),
            ],
        ],
    )


MODEL_PAGE_SIZE = 8


def effort_keyboard(current: str | None) -> InlineKeyboardMarkup:
    buttons = []
    for value in (*CODEX_EFFORTS, "default"):
        label = t("ui.model_default") if value == "default" else value
        if value == (current or "default"):
            label = "✓ " + label
        buttons.append(InlineKeyboardButton(text=label, callback_data=f"effort:{value}"))
    return InlineKeyboardMarkup(inline_keyboard=[buttons[:3], buttons[3:5], buttons[5:]])


def model_token(model: str) -> str:
    """Stay within Telegram's callback limit and keep selections stable across reorders."""
    return "id:" + sha256(model.encode()).hexdigest()[:24]


def model_keyboard(
    engine: str, current: str | None, choices: ModelList, page: int = 0
) -> InlineKeyboardMarkup:
    def button(label: str, action: str) -> InlineKeyboardButton:
        return InlineKeyboardButton(text=label, callback_data=f"model:{engine}:{action}")

    last = max(0, (len(choices.ids) - 1) // MODEL_PAGE_SIZE)
    page = min(page, last)
    start = page * MODEL_PAGE_SIZE
    rows = [
        [button(("✓ " if value == current else "") + value, model_token(value))]
        for value in choices.ids[start : start + MODEL_PAGE_SIZE]
    ]
    if last:
        rows.append(
            [
                button("←", f"page:{max(0, page - 1)}"),
                button(f"{page + 1}/{last + 1}", f"page:{page}"),
                button("→", f"page:{min(last, page + 1)}"),
            ]
        )
    rows.append([button(("" if current else "✓ ") + t("ui.model_default"), "default")])
    if choices.source != "presets":
        rows.append([button(t("ui.model_refresh"), "refresh")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def resume_keyboard(
    entries: tuple[SessionEntry, ...] | list[SessionEntry],
    *,
    page: int,
    current_session_id: str | None,
    token: str,
) -> InlineKeyboardMarkup:
    """Inline picker for /resume sessions."""
    total_pages = max(1, (len(entries) + RESUME_PAGE_SIZE - 1) // RESUME_PAGE_SIZE)
    page = max(0, min(page, total_pages - 1))
    start = page * RESUME_PAGE_SIZE
    rows: list[list[InlineKeyboardButton]] = []
    _ = current_session_id
    end = min(start + RESUME_PAGE_SIZE, len(entries))
    row: list[InlineKeyboardButton] = []
    for idx in range(start, end):
        row.append(
            InlineKeyboardButton(
                text=str(idx + 1),
                callback_data=f"rs:s:{token}:{idx}",
            )
        )
        if len(row) == _RESUME_BUTTONS_PER_ROW:
            rows.append(row)
            row = []
    if row:
        rows.append(row)

    rows.append(
        [
            InlineKeyboardButton(text="◀", callback_data=f"rs:p:{token}:{max(page - 1, 0)}"),
            InlineKeyboardButton(
                text=f"Стр. {page + 1} из {total_pages}",
                callback_data=f"rs:p:{token}:{page}",
            ),
            InlineKeyboardButton(
                text="▶",
                callback_data=f"rs:p:{token}:{min(page + 1, total_pages - 1)}",
            ),
        ]
    )
    rows.append([InlineKeyboardButton(text="✕", callback_data=f"rs:cancel:{token}")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _format_size(size: int) -> str:
    if size < 1024:
        return f"{size}B"
    if size < 1024 * 1024:
        return f"{size // 1024}K"
    return f"{size / (1024 * 1024):.1f}M"


def _format_age(mtime: float) -> str:
    import time

    age = max(0, int(time.time() - mtime))
    if age < 60:
        return f"{age}s"
    if age < 3600:
        return f"{age // 60}m"
    if age < 86400:
        return f"{age // 3600}h"
    return f"{age // 86400}d"


def _truncate_button_text(text: str) -> str:
    if len(text) <= _TELEGRAM_BUTTON_TEXT_LIMIT:
        return text
    return text[: _TELEGRAM_BUTTON_TEXT_LIMIT - 1].rstrip() + "…"
