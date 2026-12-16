# 🎬 Faceless Channel Agent

> **A content channel that runs itself, and the whole stack costs ₹0.**
> I built an AI that does the work of a full YouTube team. My job is to tap "Approve" once a week.

Every Sunday it reads the trends, picks a niche and 7 topics, and pings me on Telegram.
Once I say yes, it writes the scripts, records the voice, adds captions word by word, finds
a matching photo or clip for every scene, and cuts a separate version for every platform, each at the right size, aspect ratio,
bitrate and length limit.

Everything runs locally or on free tiers: **LangGraph, Ollama, Kokoro** (neural voice;
StyleTTS2 from ElevenLabs-Clone for a cloned voice), **faster-whisper, Openverse / Pexels,
FFmpeg and Telegram**. No subscriptions, no
cloud bill. Turns out you don't need a big budget. You need a big brain and a lot of free tiers.

## Architecture

*Two brains, one memory, zero drama.*

Two LangGraph workflows share one SQLite database. The weekly graph decides *what* to make
and waits for a human; the daily graph *makes and posts* only what was approved.

### 1. Weekly planning graph (`agent/planning_graph.py`), runs Sunday 18:00

```mermaid
flowchart LR
    S([cron: plan]) --> T[collect_trends<br/>YouTube · Google Trends]
    T --> SC[score_niches<br/>Reddit, 0-100 per niche]
    SC --> CH{choose_niche<br/>auto: best score<br/>manual: your pick}
    CH --> P[propose_plan<br/>LLM writes topics from<br/>the niche's Reddit posts]
    P --> A{{"await_approval<br/>interrupt() — graph pauses,<br/>state saved to SQLite"}}
    A -- "feedback" --> P
    A -- "use niche X" --> CH
    A -- "Approve / keep 1,3,5" --> SV[save_plan<br/>dated content calendar]
    A -- Reject --> E([end])
    SV --> E
    TG[[Telegram bot<br/>Approve · Reject · free text]] -. "Command(resume=decision)" .-> A
```

### Picking the niche: Reddit trends, auto or manual

Each niche in `config/niches.yaml` is mapped to subreddits. Every week the agent pulls
their top posts of the week and scores each niche from 0 to 100, relative to the others:

| Part | Weight | Measures |
|---|---|---|
| Demand | 55% | upvotes + 2× comments on the week's top posts (log scale) |
| Freshness | 25% | share of those posts from the last 72 h (is it heating up now?) |
| Audience | 20% | total subscribers (log scale) |

- **Auto mode:** the best-scoring niche wins. The current niche is kept unless another one
  beats it by `switch_margin` points (default 10), because switching every week hurts a channel.
- **Manual mode:** you choose the niche. Its top Reddit posts still feed the topic ideas.
- Switch modes in the dashboard (Auto / Manual toggle), with `python -m agent.cli niche --auto`
  or `--manual "Science facts"`, or for one run with `plan --niche "Science facts"`.
- On the approval screen every niche's score is shown, and **Use this** redoes the plan for
  another niche. On Telegram, reply `niche <name>`.

Reddit blocks anonymous requests, so this needs a free Reddit app (`REDDIT_CLIENT_ID` /
`REDDIT_CLIENT_SECRET`, see `.env.example`). Without it, auto mode keeps the current niche
and says so; manual mode works fully.

### 2. Daily production graph (`agent/production_graph.py`), runs daily 10:00

```mermaid
flowchart LR
    C[(calendar<br/>due topic)] --> W[write_script<br/>LLM → scenes]
    W --> V[voiceover<br/>Kokoro, local]
    V --> CA[captions<br/>faster-whisper word timestamps]
    CA --> VI[visuals<br/>matching photo or clip<br/>per scene]
    VI --> M[master render<br/>FFmpeg, -14 LUFS]
    M --> R[per-platform renders<br/>platforms.yaml]
    R --> YT[YouTube Shorts / YouTube]
    R --> IG[Instagram Reels]
    R --> FB[Facebook Reels]
```

Every node is checkpointed: if the TTS server is down at step 2, the next run resumes at
step 2 instead of rewriting the script.

### 3. Auto-resizing per platform

One master is rendered at 1080×1920 (shorts) or 1920×1080 (long). Each enabled platform in
`config/platforms.yaml` then gets its own file:

| Platform | Size | If aspect differs | Captions at | Max length |
|---|---|---|---|---|
| YouTube Shorts | 1080×1920 | crop | 70% height | 180 s |
| YouTube | 1920×1080 | blurred background pad | 86% | — |
| Instagram Reels | 1080×1920 | crop | 65% | 900 s |
| Facebook Reels | 1080×1920 | crop | 65% | 90 s |

Captions are drawn *after* reframing, at each platform's own resolution and position, so a
crop never cuts them off and they stay clear of each app's buttons. Adding a platform is a
YAML entry, not code.

## Design decisions

*Every choice here has a reason. Some of those reasons are "it was free".*

| Decision | Why |
|---|---|
| **LangGraph** for orchestration (LangChain only for model wrappers) | Weekly approval means pausing for hours or days. LangGraph's `interrupt()` + a persistent checkpointer pauses the graph mid-run and resumes it exactly there with `Command(resume=...)`. Plain LangChain chains can't wait for a human. |
| **No Rust** | The heavy work (video encoding) is already done by FFmpeg (C). Rust would add a second language and build step without making anything faster. |
| **$0 stack** | Ollama (local LLM, Gemini free tier as fallback), Kokoro (local neural voice), faster-whisper (local), Openverse / Pexels / YouTube / Google Trends free APIs, SQLite, Telegram. |
| **Kokoro as the default voice** | 82M-parameter open model (Apache-2.0): natural narration, ~4x faster than real time on a laptop CPU, no server to run. StyleTTS2 stays available for a cloned voice. |
| **Photos ranked by topic, not just keywords** | Search engines match words: "octopus" returns a fungus, "ocean reef" a golf club. Results are re-ranked by their tags against the video's topic, and people / stamps / drawings are skipped (a faceless channel shouldn't show random people). |
| **Wide photos shown sharp over a blurred fill** | Cropping a 1024 px landscape photo to 9:16 blows it up 3x and goes soft; full width over a blurred copy stays sharp. Tall photos fill the frame with a slow pan + zoom. |
| **SQLite** instead of Postgres | One file, no server. Holds both the LangGraph checkpoints and the content calendar. |
| **Telegram** for approvals | Free, works from a phone, inline buttons, and long polling needs no public URL. Only the owner's chat id is obeyed. |
| **Niche scored from Reddit, not chosen by the LLM** | The score is a transparent formula you can check and explain; the LLM only writes topics *inside* the chosen niche, using that niche's real Reddit posts as evidence. |
| **Weekly batch approval** (not per video) | One 2-minute review a week keeps a human in charge of niche and topics without becoming a daily chore. |
| **Captions as PNG overlays** | Many FFmpeg builds (including Homebrew's current one) lack libass/drawtext. Pillow-drawn PNGs work with any FFmpeg and allow word-by-word highlighting. |
| **Trend sources fail soft** | A dead API (e.g. Reddit blocking anonymous requests) is logged and skipped; the weekly plan still runs. |
| **Pluggable publishers** | Each platform is one function `publish(path, meta) -> (id, url)`. Failures are retried next run; already-posted platforms are never re-posted. |

## Testing

*I trust my code. I also test it. Confidence is great, proof is better.*

```bash
pytest
```

Runs offline, without API keys:

- **Niche scoring:** ranking, freshness, a failing subreddit, auto keeps the current niche
  within the margin and switches beyond it, manual mode, no Reddit data, saved mode.
- **Approval flow:** auto niche → revise with feedback → "use this niche" → approve a subset →
  topics saved with publish dates; manual mode; reject; Telegram replies. Fake planner + Reddit.
- **Instagram / Facebook publishers:** a fake Graph API checks the exact call sequence
  (container → upload → poll status → publish), upload headers, error messages, and the
  one-time token setup.
- **Web API:** plan → approve a subset → calendar over HTTP, input validation, one-job-at-a-time lock.
- **Script + visuals + voice:** stored topics format into the script prompt (regression), short
  drafts get expanded, footage searches are shortened, photo ranking drops fungi / golf clubs /
  stamps / people, dead photo links are skipped, both photo layouts render at the exact size,
  and the voice falls back to macOS when Kokoro isn't set up.
- **Rendering:** `python -m agent.cli demo` renders a real video end to end.

## Layout

| Path | What it does |
|---|---|
| `agent/planning_graph.py` | Weekly LangGraph: trends → plan → `interrupt()` for approval → save |
| `agent/web/` | Local web dashboard (FastAPI + one HTML page) |
| `agent/telegram_bot.py` | Approval bot (long polling, only obeys your chat id) |
| `agent/niche.py` | Reddit niche scoring and auto / manual niche choice |
| `config/niches.yaml` | Niches, their subreddits, default mode, switch margin |
| `agent/trends.py` | YouTube trending, Google Trends RSS, Reddit API (all free) |
| `agent/production_graph.py` | Daily LangGraph: script → TTS → captions → visuals → render → publish. Resumes from the failed step |
| `agent/media/` | Voice (Kokoro / StyleTTS2 / macOS), word-timed captions (Pillow PNG overlay), scene footage (Pexels / Openverse / Commons), FFmpeg rendering |
| `config/platforms.yaml` | Size, aspect, crop/blur-pad, caption position and length limit per platform |
| `agent/publish/` | YouTube, Instagram Reels and Facebook Page Reels uploaders (`meta.py` = shared Meta setup) |
| `services/styletts2_local_api.py` | AWS-free replacement for ElevenLabs-Clone's StyleTTS2 API |

## Setup

*Six commands, no credit card. Let's go.*

```bash
cd faceless-agent
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # fill in what you have; everything is free
brew install ffmpeg ollama
ollama serve &                  # or open the Ollama app
ollama pull qwen2.5:7b
python -m agent.cli setup-voice # natural voice, one-time ~180 MB download
```

Try it with no keys at all (Kokoro voice + free Openverse photos):

```bash
python -m agent.cli demo                 # vertical short → youtube_shorts, instagram_reels, facebook_reels
python -m agent.cli demo --format long   # horizontal → youtube
```

Output lands in `data/work/topic_<id>/out/`.

### Web dashboard

```bash
python -m agent.cli web        # then open http://127.0.0.1:8080
```

One page that drives the whole agent: generate the weekly plan, tick the topics to keep,
approve / request changes / reject, produce any approved topic, and play every platform
version side by side (phone frames for 9:16, wide frame for 16:9). A live activity log shows
each pipeline step. Long steps run in the background, one at a time. The **Render demo**
button works with no LLM or API keys.

### Voice

The default is **Kokoro**, a free neural voice that runs locally. `setup-voice` downloads it once.
Pick the narrator with `KOKORO_VOICE` in `.env` (`am_michael`, `am_adam`, `af_heart`,
`af_bella`, `bm_george`, `bf_emma`, ...) and the pace with `KOKORO_SPEED`. If it isn't set up,
the macOS voice is used and the log says so.

For **your own cloned voice**, follow the steps at the top of `services/styletts2_local_api.py`,
run it on port 8000 and set `TTS_PROVIDER=styletts2`. Use only a voice you own.

### Backgrounds

Each scene gets its own footage, matched to what the narration says:

1. **Pexels video** if `PEXELS_API_KEY` is set (free key at pexels.com/api; best quality).
2. Otherwise a **free photo** from Openverse (Flickr, Wikimedia, museums), else Wikimedia
   Commons, with slow motion. Only CC0, public domain, CC BY and CC BY-SA are used (they allow
   commercial use and edits); the credits are added to the video description automatically.
3. A gradient, only if nothing is found, so a video is never blocked.

### Telegram approvals

1. Message `@BotFather` → `/newbot` → put the token in `TELEGRAM_BOT_TOKEN`
2. Send your bot "hi", then `python -m agent.cli telegram-chat-id` → `TELEGRAM_CHAT_ID`
3. `python -m agent.cli bot` (keep running)

Reply in Telegram with the buttons, `keep 1,3,5`, or any text to have the plan revised.
Without Telegram, plans print in the terminal and you answer with
`python -m agent.cli approve [--keep 1,3] [--revise "..."] [--reject]`.

### YouTube upload

See the docstring in `agent/publish/youtube.py`, then run `python -m agent.cli youtube-auth` once.
Uploads stay private until Google audits your API project.

### Instagram + Facebook Reels

Needs an Instagram **professional** account linked to a Facebook Page, and a free Meta
developer app. Follow the steps at the top of `agent/publish/meta.py`, then:

```bash
python -m agent.cli meta-setup        # paste a Graph API Explorer token; stores a non-expiring Page token
```

While the app is in Development mode, Meta says posts it creates are only visible to people
with a role on the app; going Live needs Meta App Review. Limits: Instagram 100 API posts/day,
Facebook 30 Reels/day, Facebook Reels 3-90 s (longer videos are trimmed to 90 s).

## Commands

```bash
python -m agent.cli plan [--niche NAME]      # weekly plan → approval
python -m agent.cli niche [--auto | --manual NAME] [--scores]   # niche mode + Reddit scores
python -m agent.cli bot                      # Telegram listener
python -m agent.cli produce [--no-publish]   # videos due today
python -m agent.cli status                   # calendar
python -m agent.cli setup-voice              # download the Kokoro voice once
pytest                                       # offline tests: approval flow + Meta publishers
```

## Scheduling (macOS / Linux cron)

`crontab -e`:

```cron
0 18 * * 0  cd /path/to/faceless-agent && .venv/bin/python -m agent.cli plan    >> data/cron.log 2>&1
0 10 * * *  cd /path/to/faceless-agent && .venv/bin/python -m agent.cli produce >> data/cron.log 2>&1
@reboot     cd /path/to/faceless-agent && .venv/bin/python -m agent.cli bot     >> data/bot.log 2>&1
```

The Mac must be awake for these to run. For 24/7, use an Oracle Cloud Always Free VM.

## Rules the agent follows

*Clever is good, honest is mandatory. These aren't optional:*

- Every video is flagged as AI-generated (`containsSyntheticMedia` on YouTube).
- Each script must add real value and be tied to a trend signal. YouTube demonetizes
  mass-produced, repetitive content.
- Only clone a voice you own or have written permission to use.

## Status and next steps

*It already works. Now I'm making it smarter.*

- Publishers are implemented and tested against fake APIs. Posting publicly needs each
  platform's app review (Google API audit, Meta App Review).
- **Measured on a laptop (M4, 16 GB, local model):** weekly plan ~40 s; one 45-55 s Short
  ~100-130 s end to end (script ~20 s, voice ~10 s, captions ~15 s, photos ~20 s, 3 renders ~30 s).

**Known limitations** (found in live end-to-end runs):

- Photo matching uses words and tags, not vision. Unsafe photos (people, news, war, old
  archives, stamps, charts) are filtered by keywords, which catches most but not all.
- A 7B local model writes plain, sometimes generic scripts; a bigger model (or Gemini's free
  tier, `LLM_PROVIDER=gemini`) writes better ones.
- Without Reddit keys, niche choice falls back to the current niche.

**Next:**
- Face / person detection on photos (OpenCV, local) before using them.
- Show the script for review in the dashboard before rendering; regenerate a single scene.
- Background music (free library) ducked under the voice.
- Pull view counts back into niche scoring (feedback loop).
