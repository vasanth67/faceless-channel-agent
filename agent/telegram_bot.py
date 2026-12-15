"""Weekly approval over Telegram (free). Uses the raw Bot API with long polling,
so it runs on a laptop without a public URL or webhook.

Only messages from TELEGRAM_CHAT_ID are obeyed; everyone else is ignored.
"""

from __future__ import annotations

import logging
import re
import time

import httpx

from agent import store
from agent.config import settings
from agent.planning_graph import format_proposal, resume_week

log = logging.getLogger(__name__)
TG_LIMIT = 4000  # Telegram max is 4096 chars per message


def _api(method: str, **params) -> dict:
    r = httpx.post(f"https://api.telegram.org/bot{settings.telegram_token}/{method}", json=params, timeout=70)
    r.raise_for_status()
    data = r.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram {method} failed: {data}")
    return data["result"]


def send(text: str, buttons: list[list[dict]] | None = None) -> None:
    chunks = [text[i:i + TG_LIMIT] for i in range(0, len(text), TG_LIMIT)] or [""]
    for i, chunk in enumerate(chunks):
        params = {"chat_id": settings.telegram_chat_id, "text": chunk}
        if buttons and i == len(chunks) - 1:
            params["reply_markup"] = {"inline_keyboard": buttons}
        _api("sendMessage", **params)


def notify_proposal(thread_id: str, payload: dict) -> None:
    """Notify callback for planning_graph.start_week / resume_week."""
    buttons = [[
        {"text": "✅ Approve all", "callback_data": f"approve|{thread_id}"},
        {"text": "❌ Reject week", "callback_data": f"reject|{thread_id}"},
    ]]
    send(format_proposal(payload), buttons)


def print_proposal(thread_id: str, payload: dict) -> None:
    """Fallback notify when Telegram isn't configured."""
    print(f"\n[{thread_id}]\n{format_proposal(payload)}\n")
    print(f"Answer with:  python -m agent.cli approve --thread {thread_id} [--keep 1,2] | --revise '...' | --reject")


def default_notifier():
    return notify_proposal if settings.telegram_token and settings.telegram_chat_id else print_proposal


def parse_reply(text: str) -> dict:
    t = text.strip()
    low = t.lower()
    if low in {"approve", "ok", "yes", "approve all", "👍"}:
        return {"action": "approve"}
    if low in {"reject", "no", "skip"}:
        return {"action": "reject"}
    n = re.fullmatch(r"niche\s+(.+)", t, re.IGNORECASE)
    if n:
        return {"action": "revise", "niche": n.group(1).strip()}
    m = re.fullmatch(r"keep\s+([\d,\s]+)", low)
    if m:
        return {"action": "approve", "keep": [int(x) for x in re.findall(r"\d+", m.group(1))]}
    return {"action": "revise", "feedback": t}


def _handle(thread_id: str, decision: dict) -> None:
    send({"approve": "👍 Saving the plan…", "reject": "Week rejected. No videos will be made.",
          "revise": "🔁 Revising with your feedback, give me a minute…"}[decision["action"]])
    result = resume_week(thread_id, decision, notify_proposal)
    if result["status"] == "saved":
        send(f"✅ Saved {len(result['saved_ids'])} videos to the calendar.")


def run_bot() -> None:
    if not (settings.telegram_token and settings.telegram_chat_id):
        raise SystemExit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env first.")
    offset = int(store.get_kv("tg_offset", "0"))
    log.info("Telegram approval bot running. Ctrl+C to stop.")
    while True:
        try:
            updates = _api("getUpdates", offset=offset, timeout=60, allowed_updates=["message", "callback_query"])
        except Exception as e:
            log.warning("poll failed: %s", e)
            time.sleep(10)
            continue
        for u in updates:
            offset = u["update_id"] + 1
            store.set_kv("tg_offset", str(offset))
            try:
                _dispatch(u)
            except Exception as e:
                log.exception("failed to handle update")
                send(f"⚠️ Error: {e}")


def _dispatch(u: dict) -> None:
    if cb := u.get("callback_query"):
        if str(cb["message"]["chat"]["id"]) != settings.telegram_chat_id:
            return
        _api("answerCallbackQuery", callback_query_id=cb["id"])
        action, thread_id = cb["data"].split("|", 1)
        _handle(thread_id, {"action": action})
    elif msg := u.get("message"):
        if str(msg["chat"]["id"]) != settings.telegram_chat_id or "text" not in msg:
            return
        if msg["text"].startswith("/"):
            send("Commands: reply 'approve', 'reject', 'keep 1,3,5', or any feedback to revise.")
            return
        thread_id = store.latest_pending()
        if not thread_id:
            send("Nothing is waiting for approval right now.")
            return
        _handle(thread_id, parse_reply(msg["text"]))


def find_chat_id() -> None:
    """Print chat ids that have messaged the bot (setup helper)."""
    for u in _api("getUpdates"):
        if m := u.get("message"):
            print(m["chat"]["id"], m["chat"].get("username") or m["chat"].get("title"))
