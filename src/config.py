import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("DB_PATH", PROJECT_ROOT / "synthetic_startup.sqlite"))
DATABASE_INSIGHT_PATH = PROJECT_ROOT / "DATABASE_INSIGHT.MD"

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")
SLACK_APP_TOKEN = os.environ.get("SLACK_APP_TOKEN", "")
SLACK_SIGNING_SECRET = os.environ.get("SLACK_SIGNING_SECRET", "")
MODEL_NAME = "gpt-4o"

MAX_LIMIT = 50
QUERY_TIMEOUT_SECONDS = 10

BLOCKED_SQL_KEYWORDS = frozenset({
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
    "ATTACH", "DETACH", "PRAGMA", "VACUUM", "REINDEX", "REPLACE",
    "GRANT", "REVOKE", "SAVEPOINT", "RELEASE", "BEGIN", "COMMIT",
    "ROLLBACK", "LOAD_EXTENSION", "MERGE", "TRUNCATE", "RENAME",
})
