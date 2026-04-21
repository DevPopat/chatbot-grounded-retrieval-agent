# Northstar Signal Chatbot Agent

A retrieval-grounded chatbot for Northstar Signal's customer data, built with LangGraph and OpenAI GPT-4o. Supports both Slack and terminal interfaces.

![Northstar Signal](docs/NorthStart_icon.png)

**→ [Interactive architecture diagram](https://devpopat.github.io/chatbot-grounded-retrieval-agent/)**

The agent uses a 2-node architecture:
1. **Query Planner** — Resolves entity names (customers, products, competitors) and outputs a structured research plan
2. **Researcher** — Executes SQL queries, full-text search, and artifact retrieval to answer the question

## Prerequisites

- Python 3.11+
- OpenAI API key
- SQLite database (`synthetic_startup.sqlite`)
- Slack app (for Slack mode)

## Setup

### 1. Install dependencies

```bash
pip install -e .
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in your keys:

```
OPENAI_API_KEY=your-openai-api-key
SLACK_BOT_TOKEN=xoxb-your-bot-token
SLACK_APP_TOKEN=xapp-your-app-token
SLACK_SIGNING_SECRET=your-signing-secret
```

Optionally set a custom database path:
```
DB_PATH=/path/to/your.sqlite
```

### 3. Slack app setup

1. Go to [api.slack.com/apps](https://api.slack.com/apps) and create a new app
2. Enable **Socket Mode** (Settings > Socket Mode > toggle ON) — generate an app-level token with `connections:write` scope
3. Subscribe to **events** (Event Subscriptions > Subscribe to bot events):
   - `app_mention`
4. Add **OAuth scopes** (OAuth & Permissions > Scopes > Bot Token Scopes):
   - `app_mentions:read`
   - `chat:write`
   - `channels:history` (for thread recovery)
   - `reactions:write`
5. Install the app to your workspace and copy the **Bot User OAuth Token**
6. Copy the **Signing Secret** from Basic Information
7. Add all three values to your `.env`

## Usage

### Slack mode (default)

```bash
python3 -m src.main
```

- Mention the bot in any channel: `@bot how many customers are at risk?`
- The bot responds in a thread
- Reply in the thread for follow-up questions (multi-turn conversation)
- New top-level mentions start fresh conversations

### Terminal mode

```bash
python3 -m src.main --terminal
```

Add `--verbose` or `-v` to see the query plan and tool calls:

```bash
python3 -m src.main --terminal --verbose
```

Terminal commands:
- `verbose` — toggle verbose mode
- `clear` — reset conversation
- `quit` — exit

## Video demo

https://github.com/devpopat/chatbot-grounded-retrieval-agent/raw/main/docs/video_demo.mp4
