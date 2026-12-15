"""Command line entry point:  python -m agent.cli <command>"""

from __future__ import annotations

import argparse
import logging
from datetime import date

from agent import store


def cmd_plan(args):
    from agent.planning_graph import start_week
    from agent.telegram_bot import default_notifier

    result = start_week(default_notifier())
    print(f"{result.get('thread_id', '')}: {result['status']}")


def cmd_approve(args):
    from agent.planning_graph import resume_week
    from agent.telegram_bot import default_notifier

    thread = args.thread or store.latest_pending()
    if not thread:
        raise SystemExit("Nothing is waiting for approval.")
    if args.reject:
        decision = {"action": "reject"}
    elif args.revise:
        decision = {"action": "revise", "feedback": args.revise}
    else:
        decision = {"action": "approve"}
        if args.keep:
            decision["keep"] = [int(x) for x in args.keep.split(",")]
    result = resume_week(thread, decision, default_notifier())
    print(f"{thread}: {result['status']} {result.get('saved_ids', '')}")


def cmd_bot(args):
    from agent.telegram_bot import run_bot

    run_bot()


def cmd_chat_id(args):
    from agent.telegram_bot import find_chat_id

    find_chat_id()


def cmd_produce(args):
    from agent.production_graph import produce

    topics = [store.get_topic(args.topic_id)] if args.topic_id else store.due_topics(date.today())
    if not topics:
        print("Nothing due today.")
        return
    for topic in topics[: args.limit]:
        print(f"▶ topic {topic['id']}: {topic['title']}")
        state = produce(topic, publish=not args.no_publish)
        for platform, path in state.get("outputs", {}).items():
            print(f"   {platform:16s} {path}")
        for platform, url in (state.get("published") or {}).items():
            print(f"   posted {platform}: {url}")


def cmd_status(args):
    for t in store.list_topics():
        err = f"  ⚠ {t['error'][:60]}" if t.get("error") else ""
        print(f"{t['id']:4d} {t['publish_on']} {t['status']:10s} [{t['format']}] {t['title']}{err}")


def cmd_youtube_auth(args):
    from agent.publish.youtube import credentials

    credentials(interactive=True)
    print("YouTube authorised.")


def cmd_meta_setup(args):
    from getpass import getpass

    from agent.publish import meta

    token = getpass("Paste the user access token from Graph API Explorer (hidden): ").strip()
    cfg = meta.setup(token, args.page_id)
    print(f"Facebook Page: {cfg['page_name']} ({cfg['page_id']})")
    print(f"Instagram: @{cfg['ig_username']}" if cfg["ig_user_id"]
          else "Instagram: no professional account linked to this Page (Instagram posting disabled)")
    print("Saved to data/meta.json")


def cmd_demo(args):
    """Render a full test video offline: macOS voice, placeholder visuals, fixed script."""
    import os

    os.environ["TTS_PROVIDER"] = "say"
    from agent.production_graph import VideoScript, produce

    ids = store.save_week("DEMO", "science facts", [{
        "publish_on": date.today().isoformat(), "title": "Why octopuses have three hearts",
        "hook": "Octopuses have three hearts, and one of them stops when they swim.",
        "angle": "Biology explained simply", "format": args.format, "keywords": ["octopus", "ocean"],
    }])
    demo = VideoScript(
        title="Why octopuses have three hearts",
        description="A quick look at the strange circulatory system of the octopus.",
        tags=["octopus", "ocean", "science", "animals"],
        scenes=[
            {"narration": "Octopuses have three hearts, and one of them stops when they swim.", "footage_query": "octopus"},
            {"narration": "Two small hearts pump blood through the gills to pick up oxygen.", "footage_query": "ocean reef"},
            {"narration": "The third heart sends that blood around the rest of the body.", "footage_query": "deep sea"},
            {"narration": "Their blood is blue, because it uses copper instead of iron.", "footage_query": "blue water"},
            {"narration": "Follow for more strange facts about the ocean.", "footage_query": "ocean waves"},
        ],
    )
    state = produce(store.get_topic(ids[0]), publish=False, script_writer=lambda topic: demo)
    for platform, path in state["outputs"].items():
        print(f"{platform:16s} {path}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("plan", help="research trends and send this week's plan for approval").set_defaults(fn=cmd_plan)

    a = sub.add_parser("approve", help="answer a pending weekly plan from the terminal")
    a.add_argument("--thread")
    a.add_argument("--keep", help="approve only these topic numbers, e.g. 1,3,5")
    a.add_argument("--revise", metavar="FEEDBACK")
    a.add_argument("--reject", action="store_true")
    a.set_defaults(fn=cmd_approve)

    sub.add_parser("bot", help="run the Telegram approval bot").set_defaults(fn=cmd_bot)
    sub.add_parser("telegram-chat-id", help="print your Telegram chat id").set_defaults(fn=cmd_chat_id)

    pr = sub.add_parser("produce", help="make (and publish) videos due today")
    pr.add_argument("--topic-id", type=int)
    pr.add_argument("--limit", type=int, default=1)
    pr.add_argument("--no-publish", action="store_true")
    pr.set_defaults(fn=cmd_produce)

    sub.add_parser("status", help="show the content calendar").set_defaults(fn=cmd_status)
    sub.add_parser("youtube-auth", help="one-time YouTube OAuth").set_defaults(fn=cmd_youtube_auth)

    ms = sub.add_parser("meta-setup", help="one-time Facebook Page + Instagram token setup")
    ms.add_argument("--page-id", help="which Page, if you manage several")
    ms.set_defaults(fn=cmd_meta_setup)

    d = sub.add_parser("demo", help="render a test video offline (no API keys needed)")
    d.add_argument("--format", choices=["short", "long"], default="short")
    d.set_defaults(fn=cmd_demo)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
