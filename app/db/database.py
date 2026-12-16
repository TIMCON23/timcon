from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.engine import Engine
from app.core.config import get_settings
from pathlib import Path
from urllib.parse import urlparse
import re
import os

settings = get_settings()

database_url = settings.DATABASE_URL
if database_url.startswith("postgres://"):
    database_url = database_url.replace("postgres://", "postgresql://", 1)
if database_url.startswith("postgresql://"):
    database_url = database_url.replace("postgresql://", "postgresql+psycopg://", 1)

engine_options = {}
if database_url.startswith("sqlite"):
    parsed = urlparse(database_url)
    if parsed.path and parsed.path not in ("", "/"):
        raw_path = parsed.path
        if re.match(r"^/[A-Za-z]:/", raw_path):
            raw_path = raw_path[1:]
        db_path = Path(raw_path)
        if os.name == "nt" and re.match(r"^[A-Za-z]:/", raw_path):
            db_path = Path(raw_path.replace("/", "\\"))
            database_url = f"sqlite:///{raw_path.replace(chr(92), '/')}"
        if db_path.anchor:
            db_path.parent.mkdir(parents=True, exist_ok=True)
    engine_options["connect_args"] = {"check_same_thread": False}

engine = create_engine(database_url, **engine_options)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def ensure_gateway_command_payload_column(bind: Engine = engine) -> None:
    inspector = inspect(bind)
    if "gateway_commands" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("gateway_commands")}
    if "payload_json" not in columns:
        with bind.begin() as connection:
            connection.execute(
                text("ALTER TABLE gateway_commands ADD COLUMN payload_json TEXT")
            )


def ensure_sensor_reading_timestamp_columns(bind: Engine = engine) -> None:
    inspector = inspect(bind)
    if "sensor_readings" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("sensor_readings")}
    with bind.begin() as connection:
        if "received_at" not in columns:
            connection.execute(
                text("ALTER TABLE sensor_readings ADD COLUMN received_at DATETIME")
            )
        if "source_timestamp" not in columns:
            connection.execute(
                text("ALTER TABLE sensor_readings ADD COLUMN source_timestamp DATETIME")
            )
        if "timestamp_quality" not in columns:
            connection.execute(
                text("ALTER TABLE sensor_readings ADD COLUMN timestamp_quality VARCHAR(32)")
            )


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
