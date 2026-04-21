"""Slack bot interface for the chatbot agent using Socket Mode."""

import logging
import re

from langchain_core.messages import AIMessage, HumanMessage
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

from src.config import SLACK_BOT_TOKEN, SLACK_APP_TOKEN, SLACK_SIGNING_SECRET
from src.graph import trim_to_conversation_turns

logger = logging.getLogger(__name__)

SLACK_MSG_LIMIT = 4000


def _markdown_to_slack(text: str) -> str:
    """Convert standard Markdown to Slack mrkdwn format.

    Preserves code blocks and inline code, converts headers to bold,
    **bold** to *bold*, and [text](url) to <url|text>.
    """
    # Extract code blocks and inline code to protect them from conversion
    placeholders = []

    def _save_code(match):
        placeholders.append(match.group(0))
        return f"\x00CODE{len(placeholders) - 1}\x00"

    # Protect fenced code blocks first, then inline code
    text = re.sub(r"```[\s\S]*?```", _save_code, text)
    text = re.sub(r"`[^`]+`", _save_code, text)

    # Convert headers: ### Heading → *Heading*
    text = re.sub(r"^#{1,6}\s+(.+)$", r"*\1*", text, flags=re.MULTILINE)

    # Convert bold: **text** → *text*
    text = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)

    # Convert links: [text](url) → <url|text>
    text = re.sub(r"\[(.+?)\]\((.+?)\)", r"<\2|\1>", text)

    # Restore code blocks
    for i, code in enumerate(placeholders):
        text = text.replace(f"\x00CODE{i}\x00", code)

    return text


def _strip_mention(text: str) -> str:
    """Remove <@BOT_ID> mentions from message text."""
    return re.sub(r"<@[A-Z0-9]+>\s*", "", text).strip()


def _split_message(text: str) -> list[str]:
    """Split a message into chunks that fit Slack's character limit."""
    if len(text) <= SLACK_MSG_LIMIT:
        return [text]

    chunks = []
    while text:
        if len(text) <= SLACK_MSG_LIMIT:
            chunks.append(text)
            break
        # Try to split at a newline near the limit
        split_at = text.rfind("\n", 0, SLACK_MSG_LIMIT)
        if split_at == -1 or split_at < SLACK_MSG_LIMIT // 2:
            # No good newline — split at limit
            split_at = SLACK_MSG_LIMIT
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")
    return chunks


def _rebuild_state_from_thread(client, channel: str, thread_ts: str, bot_user_id: str) -> dict:
    """Rebuild agent state from Slack thread history.

    Called when a thread_ts is not in the in-memory cache (e.g., after
    a bot restart). Fetches all messages in the thread and converts them
    to LangGraph messages.
    """
    result = client.conversations_replies(channel=channel, ts=thread_ts)
    messages = []

    for msg in result.get("messages", []):
        text = msg.get("text", "").strip()
        if not text:
            continue

        if msg.get("user") == bot_user_id:
            messages.append(AIMessage(content=text))
        else:
            # Strip bot mentions from user messages
            clean_text = _strip_mention(text)
            if clean_text:
                messages.append(HumanMessage(content=clean_text))

    return {"messages": messages}


def start_slack_bot(agent):
    """Start the Slack bot with Socket Mode."""
    app = App(token=SLACK_BOT_TOKEN, signing_secret=SLACK_SIGNING_SECRET)

    # In-memory conversation cache: {thread_ts: AgentState}
    conversations: dict[str, dict] = {}

    # Get bot's own user ID for filtering
    auth_result = app.client.auth_test()
    bot_user_id = auth_result["user_id"]
    logger.info("Bot user ID: %s", bot_user_id)

    @app.event("app_mention")
    def handle_mention(event, client, say):
        channel = event["channel"]
        text = _strip_mention(event.get("text", ""))
        ts = event["ts"]
        thread_ts = event.get("thread_ts", ts)

        if not text:
            return

        # Add thinking reaction + placeholder message
        placeholder_ts = None
        try:
            client.reactions_add(channel=channel, timestamp=ts, name="thinking_face")
        except Exception:
            pass
        try:
            placeholder = client.chat_postMessage(
                channel=channel, thread_ts=thread_ts, text=":hourglass_flowing_sand: _Thinking..._"
            )
            placeholder_ts = placeholder["ts"]
        except Exception:
            pass

        try:
            # Get or rebuild conversation state
            if thread_ts in conversations:
                state = conversations[thread_ts]
            elif thread_ts != ts:
                # Reply in a thread we don't have cached — rebuild from history
                logger.info("Rebuilding state for thread %s", thread_ts)
                state = _rebuild_state_from_thread(client, channel, thread_ts, bot_user_id)
                conversations[thread_ts] = state
            else:
                # New top-level mention — fresh conversation
                state = {"messages": []}
                conversations[thread_ts] = state

            # Add the new user message
            state["messages"].append(HumanMessage(content=text))

            # Invoke the agent
            result = agent.invoke(state)
            # Cache only the trimmed conversational thread (drop tool trace)
            conversations[thread_ts] = {
                "messages": trim_to_conversation_turns(result["messages"])
            }

            # Extract the final AI response
            final_msg = result["messages"][-1]
            response_text = final_msg.content if isinstance(final_msg, AIMessage) else str(final_msg)
            response_text = _markdown_to_slack(response_text)

            # Post response: update placeholder with first chunk, post rest as new messages
            chunks = _split_message(response_text)
            if placeholder_ts and chunks:
                client.chat_update(
                    channel=channel, ts=placeholder_ts, text=chunks[0]
                )
                for chunk in chunks[1:]:
                    say(text=chunk, thread_ts=thread_ts)
            else:
                for chunk in chunks:
                    say(text=chunk, thread_ts=thread_ts)

        except Exception:
            logger.exception("Error processing message")
            error_text = "Sorry, I encountered an error processing your request. Please try again."
            if placeholder_ts:
                try:
                    client.chat_update(
                        channel=channel, ts=placeholder_ts, text=error_text
                    )
                except Exception:
                    say(text=error_text, thread_ts=thread_ts)
            else:
                say(text=error_text, thread_ts=thread_ts)

        finally:
            # Remove thinking reaction
            try:
                client.reactions_remove(channel=channel, timestamp=ts, name="thinking_face")
            except Exception:
                pass

    handler = SocketModeHandler(app, SLACK_APP_TOKEN)
    logger.info("Slack bot starting in Socket Mode...")
    print("Slack bot is running. Press Ctrl+C to stop.")
    handler.start()
