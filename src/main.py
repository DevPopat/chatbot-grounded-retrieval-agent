"""Entry point for the chatbot agent."""

import logging
import sys

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(name)s %(levelname)s: %(message)s")

from src.config import OPENAI_API_KEY, DB_PATH


def main():
    if not OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY not set. Add it to .env or export it.")
        sys.exit(1)
    if not DB_PATH.exists():
        print(f"Error: Database not found at {DB_PATH}")
        sys.exit(1)

    from src.graph import build_agent

    agent = build_agent()

    if "--terminal" in sys.argv:
        from src.chat_interface import TerminalChat

        verbose = "--verbose" in sys.argv or "-v" in sys.argv
        chat = TerminalChat(agent, verbose=verbose)
        chat.run()
    else:
        from src.config import SLACK_BOT_TOKEN, SLACK_APP_TOKEN, SLACK_SIGNING_SECRET

        if not SLACK_BOT_TOKEN or not SLACK_APP_TOKEN or not SLACK_SIGNING_SECRET:
            print(
                "Error: SLACK_BOT_TOKEN, SLACK_APP_TOKEN, and SLACK_SIGNING_SECRET "
                "must be set in .env. Use --terminal for local dev."
            )
            sys.exit(1)

        from src.slack_interface import start_slack_bot

        start_slack_bot(agent)


if __name__ == "__main__":
    main()
