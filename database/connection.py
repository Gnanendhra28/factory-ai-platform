import logging
import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

load_dotenv()

logger = logging.getLogger(__name__)

db_host = os.getenv("DATABASE_HOST")
db_port = os.getenv("DATABASE_PORT", "5432")
db_name = os.getenv("DATABASE_NAME", "smartfactory")
db_user = os.getenv("DATABASE_USER")
db_password = os.getenv("DATABASE_PASSWORD")

if os.getenv("DATABASE_URL"):
    DATABASE_URL = os.getenv("DATABASE_URL")
elif db_user and db_password and db_host:
    DATABASE_URL = f"postgresql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
elif db_host:
    DATABASE_URL = f"postgresql://{db_host}:{db_port}/{db_name}"
else:
    DATABASE_URL = "postgresql://localhost/smartfactory"

try:
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
except (OperationalError, Exception) as exc:
    logger.warning(
        "PostgreSQL unreachable at %s (%s). Falling back to SQLite.",
        DATABASE_URL,
        exc,
    )
    sqlite_path = Path(__file__).resolve().parent / "smartfactory.db"
    sqlite_url = f"sqlite:///{sqlite_path}"
    engine = create_engine(sqlite_url)
