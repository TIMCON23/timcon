from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.engine import Engine
from app.core.config import get_settings

settings = get_settings()

engine = create_engine(
    settings.DATABASE_URL, connect_args={"check_same_thread": False}
)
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


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
