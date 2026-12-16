"""Command line entry point:  python -m agent.cli <command>"""

from __future__ import annotations

import argparse
import logging
from datetime import date

from agent import store


def cmd_plan(args):
    from agent.planning_graph import start_week
    from agent.telegram_bot import default_notifier

    result = start_week(default_notifier(), mode=args.mode, niche=args.niche)
    print(f"{result.get('thread_id', '')}: {result['status']}")


def cmd_niche(args):
    from agent import niche

    if args.auto:
        niche.set_mode("auto")
    elif args.manual:
        niche.set_mode("manual", args.manual)
    m = niche.get_mode()
    print(f"Niche mode: {m['mode']}" + (f" ({m['manual_niche']})" if m["mode"] == "manual" else ""))
    if args.scores:
        from agent.trends import reddit_connected

        if not reddit_connected():
            raise SystemExit("Reddit isn't connected: add REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET to .env")
        for r in niche.score_niches():
            score = f"{r['score']:>3}" if r["available"] else "n/a"
            print(f"  {score}  {r['niche']:30s} {r['upvotes']:>8,} upvotes {r['comments']:>7,} comments "
                  f"{round(100 * r['fresh_share']):>3}% fresh  {', '.join('r/' + s for s in r['subreddits'])}")


def cmd_setup_voice(args):
    from agent.media import tts

    d = tts.setup_kokoro()
    print(f"Kokoro voice files are in {d}")
    print("Test it: python -m agent.cli demo   (or set KOKORO_VOICE in .env to change the voice)")


def cmd_approve(args):
    from agent.planning_graph import resume_week
    from agent.telegram_bot import default_notifier

    thread = args.thread or store.latest_pending()
    if not thread:
        raise SystemExit("Nothing is waiting for approval.")
    if args.reject:
        decision = {"action": "reject"}
    elif args.niche:
        decision = {"action": "revise", "niche": args.niche, "feedback": args.revise or ""}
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
    from agent.demo import run_demo

    for platform, path in run_demo(args.format)["outputs"].items():
        print(f"{platform:16s} {path}")


def cmd_web(args):
    import uvicorn

    print(f"Dashboard: http://127.0.0.1:{args.port}")
    uvicorn.run("agent.web.server:app", host="127.0.0.1", port=args.port, log_level="warning")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("phonemizer").setLevel(logging.ERROR)  # harmless "words count mismatch" on every run
    p = argparse.ArgumentParser(prog="agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan", help="research trends and send this week's plan for approval")
    pl.add_argument("--mode", choices=["auto", "manual"], help="override the saved niche mode for this run")
    pl.add_argument("--niche", help="use this niche for this run (implies manual)")
    pl.set_defaults(fn=cmd_plan)

    sub.add_parser("setup-voice", help="download the free Kokoro neural voice once (~180 MB)").set_defaults(
        fn=cmd_setup_voice)

    ni = sub.add_parser("niche", help="show or set the niche mode; --scores to score niches from Reddit")
    ni.add_argument("--auto", action="store_true", help="let the agent pick the niche from Reddit trends")
    ni.add_argument("--manual", metavar="NICHE", help="always use this niche")
    ni.add_argument("--scores", action="store_true", help="score every niche from Reddit now")
    ni.set_defaults(fn=cmd_niche)

    a = sub.add_parser("approve", help="answer a pending weekly plan from the terminal")
    a.add_argument("--thread")
    a.add_argument("--keep", help="approve only these topic numbers, e.g. 1,3,5")
    a.add_argument("--revise", metavar="FEEDBACK")
    a.add_argument("--reject", action="store_true")
    a.add_argument("--niche", help="redo the plan for this niche instead")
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

    w = sub.add_parser("web", help="open the web dashboard")
    w.add_argument("--port", type=int, default=8080)
    w.set_defaults(fn=cmd_web)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
