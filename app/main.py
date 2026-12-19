from fastapi import FastAPI, Header, HTTPException # Імпорт основних класів FastAPI
from fastapi.responses import StreamingResponse # Імпорт для потокового повернення CSV-файлу
from fastapi.staticfiles import StaticFiles # Імпорт для роботи зі статичними файлами (CSS/JS)
from sqlalchemy import or_
from app.core.config import get_settings # Функція отримання налаштувань проекту
from app.db import models # Імпорт моделей бази даних
from app.db.database import (
    engine,
    SessionLocal,
    ensure_gateway_command_payload_column,
    ensure_sensor_reading_timestamp_columns,
) # Об'єкти роботи з базою даних
from app.mqtt_client import mqtt_handler # Наш обробник MQTT повідомлень
import contextlib # Модуль для створення асинхронних менеджерів контексту
from pydantic import BaseModel, Field # Клас для створення схем валідації вхідних даних
import csv
import io
import json # Модуль для роботи з форматом даних JSON
import hmac
import math
import re
from datetime import datetime, timezone
from typing import Any, Optional

# Схема даних для запиту на керування реле (те, що приходить від кнопок інтерфейсу)
class RelayControlRequest(BaseModel): # Визначаємо структуру JSON-об'єкта команди
    agent_id: str # Ідентифікатор модуля або слота (наприклад, "Module_A" або "gw1")
    relay_name: str # Назва конкретного реле (наприклад, "heater", "rc1", "rb2")
    state: str # Бажаний стан ("on"/"off" або "1"/"0")
    bridge_id: Optional[str] = None # Ідентифікатор/MAC шлюзу ESP8266 (опціонально)
    target: Optional[str] = None # Слот шлюзу ("gw1", "gw2", "gw3", "c2")
    mac: Optional[str] = None # MAC-адреса вузла (опціонально)
    mod: Optional[str] = None # Цільовий модуль ("B", "C", "R")
    ch: Optional[int] = None # Номер каналу реле (0..4)


class GatewayCommandRequest(BaseModel):
    bridge_id: Optional[str] = None
    target: str = Field(default="gw1", min_length=1, max_length=32)
    mac: Optional[str] = Field(default=None, max_length=32)
    mod: str = Field(default="C", min_length=1, max_length=8)
    ch: Optional[int] = Field(default=None, ge=0, le=4)
    state: Optional[int] = Field(default=None, ge=0, le=1)
    kind: str = Field(default="relay", min_length=1, max_length=16)
    setting: Optional[str] = Field(default=None, max_length=32)
    value: Optional[float] = None

settings = get_settings() # Ініціалізуємо змінні налаштувань

# Створення таблиць у базі даних при старті сервера, якщо вони не існують
models.Base.metadata.create_all(bind=engine) #
ensure_gateway_command_payload_column()
ensure_sensor_reading_timestamp_columns()

import logging # Бібліотека для ведення логів роботи сервера
import sys # Системний модуль для виводу у стандартний потік

# Налаштування логування для виводу інформаційних повідомлень у консоль
logging.basicConfig( #
    stream=sys.stdout, # Вивід у консоль
    level=logging.INFO, # Рівень деталізації
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s' # Формат рядка логу
)

@contextlib.asynccontextmanager # Декоратор для функцій керування ресурсами при запуску/зупинці
async def lifespan(app: FastAPI): # Функція, що виконується під час роботи сервера
    # Дії при запуску сервера
    print("Starting TIMCON Server...") # Повідомлення про старт
    import asyncio # Імпорт для доступу до циклу подій
    # Запускаємо MQTT клієнт, передаючи йому поточний асинхронний цикл
    mqtt_handler.start(loop=asyncio.get_running_loop()) #
    yield # Точка, де сервер починає приймати запити
    # Дії при вимкненні сервера
    print("Shutting down...") # Повідомлення про завершення
    mqtt_handler.stop() # Зупиняємо MQTT з'єднання коректно

# Створення екземпляру додатку FastAPI
app = FastAPI( #
    title=settings.PROJECT_NAME, # Назва проекту з конфігурації
    version=settings.VERSION, # Версія проекту
    lifespan=lifespan # Прив'язка менеджера життєвого циклу
)

import os # Модуль для роботи з операційною системою та файлами

# Перевірка наявності папки для статичних файлів та її створення за необхідності
static_dir = os.path.join(os.path.dirname(__file__), "static") # Шлях до папки static
if not os.path.exists(static_dir): # Якщо папки немає
    os.makedirs(static_dir) # Створити папку

# Підключення папки зі статичними файлами до веб-сервера
app.mount("/static", StaticFiles(directory=static_dir), name="static") #

from fastapi.responses import HTMLResponse # Клас для повернення HTML відповідей
from fastapi.templating import Jinja2Templates # Двигун для роботи з HTML-шаблонами
from fastapi import Request # Об'єкт запиту для передачі у шаблони

# Налаштування папки з шаблонами
templates = Jinja2Templates(directory="app/templates") #

@app.get("/", response_class=HTMLResponse) # Маршрут для головної сторінки (Dashboard)
async def read_root(request: Request): # Функція обробки запиту
    # Повертаємо відрендерену сторінку dashboard.html
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={"request": request},
    )

@app.get("/incubator", response_class=HTMLResponse)
async def incubator_dashboard(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="dashboard_incubator.html",
        context={"request": request},
    )

@app.get("/health") # Маршрут для перевірки стану працездатності сервера
def health_check(): # Проста функція перевірки
    mqtt_connected = mqtt_handler.client.is_connected()
    return {"status": "ok", "mqtt": "connected" if mqtt_connected else "disconnected"}

def _extract_api_key(
    x_api_key: Optional[str],
    authorization: Optional[str],
) -> str:
    """Extract API key from Authorization: Bearer <token> or X-API-Key."""
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    return (x_api_key or "").strip()


def _verify_api_key(
    expected_key: str,
    x_api_key: Optional[str],
    authorization: Optional[str],
    disabled_detail: str,
) -> None:
    """Verify Bearer or X-API-Key token against configured secret."""
    if not expected_key:
        raise HTTPException(status_code=503, detail=disabled_detail)
    provided_key = _extract_api_key(x_api_key, authorization)
    if not provided_key or not hmac.compare_digest(provided_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid API key")


def _parse_binary_state(raw_state: str) -> Optional[int]:
    val = (raw_state or "").strip().lower()
    if val in ("1", "on", "true"):
        return 1
    if val in ("0", "off", "false"):
        return 0
    return None


def _build_gateway_command_from_control(data: RelayControlRequest) -> Optional[GatewayCommandRequest]:
    """Convert RelayControlRequest into GatewayCommandRequest when targeting ESP8266 relays."""
    state_int = _parse_binary_state(data.state)
    if state_int is None:
        return None

    mod = data.mod.strip().upper() if data.mod else None
    ch = data.ch
    if mod is None or ch is None:
        match = re.fullmatch(r"r([bc])([0-4])", data.relay_name.strip().lower())
        if match:
            mod = match.group(1).upper()
            ch = int(match.group(2))

    if mod is None or ch is None or not (0 <= ch <= 4):
        return None

    target = (data.target or data.agent_id or "gw1").strip() or "gw1"
    return GatewayCommandRequest(
        bridge_id=data.bridge_id.strip() if data.bridge_id else None,
        target=target[:32],
        mac=data.mac.strip().upper() if data.mac else None,
        mod=mod[:8],
        ch=ch,
        state=state_int,
    )


def _enqueue_gateway_command(cmd: GatewayCommandRequest) -> dict[str, Any]:
    """Persist a gateway command in SQLite for delivery on the next ESP8266 POST."""
    kind = cmd.kind.strip().lower()
    mod = cmd.mod.strip().upper()
    payload_json = None

    if kind == "relay":
        if (
            mod not in ("B", "C")
            or cmd.ch is None
            or cmd.state is None
            or (cmd.ch == 0 and (mod != "C" or cmd.state != 0))
        ):
            raise HTTPException(status_code=422, detail="Invalid relay command")
    elif kind == "setting":
        supported_settings = {
            "B": {"min_temp", "max_temp"},
            "C": {
                "min_t_air",
                "max_t_air",
                "min_hum",
                "max_hum",
                "min_f1",
                "max_f1",
                "min_f2",
                "max_f2",
                "max_co2",
                "max_smoke",
            },
        }
        setting_name = (cmd.setting or "").strip()
        if (
            mod not in supported_settings
            or setting_name not in supported_settings.get(mod, set())
            or cmd.value is None
            or not math.isfinite(cmd.value)
        ):
            raise HTTPException(status_code=422, detail="Invalid module setting")
        if mod == "B" and (
            not -20 <= cmd.value <= 50
            or abs(cmd.value * 2 - round(cmd.value * 2)) > 1e-9
        ):
            raise HTTPException(
                status_code=422,
                detail="Veranda temperature thresholds must be between -20 and 50 in 0.5 degree steps",
            )
        if setting_name in ("max_co2", "max_smoke") and (
            cmd.value < 0 or cmd.value >= 2147483648 or not cmd.value.is_integer()
        ):
            raise HTTPException(
                status_code=422,
                detail="CO2 and smoke thresholds must be non-negative 32-bit integers",
            )
        if setting_name in ("min_hum", "max_hum") and not 0 <= cmd.value <= 100:
            raise HTTPException(
                status_code=422,
                detail="Humidity thresholds must be between 0 and 100",
            )
        payload_json = json.dumps(
            {
                "kind": "setting",
                "mod": mod,
                "setting": setting_name,
                "value": cmd.value,
            },
            allow_nan=False,
            separators=(",", ":"),
        )
    else:
        raise HTTPException(status_code=422, detail="Unsupported gateway command kind")

    db = SessionLocal()
    try:
        record = models.GatewayCommand(
            bridge_id=cmd.bridge_id.strip() if cmd.bridge_id else None,
            target=cmd.target.strip(),
            mac=cmd.mac.strip().upper() if cmd.mac else None,
            mod=mod,
            ch=cmd.ch if cmd.ch is not None else 0,
            state=cmd.state if cmd.state is not None else 0,
            payload_json=payload_json,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        out = {
            "id": record.id,
            "target": record.target,
            "mod": record.mod,
        }
        if payload_json:
            out.update(json.loads(payload_json))
        else:
            out["ch"] = record.ch
            out["state"] = record.state
        if record.mac:
            out["mac"] = record.mac
        if record.bridge_id:
            out["bridge_id"] = record.bridge_id
        return out
    finally:
        db.close()


def _pop_pending_gateway_commands(
    db,
    bridge_identifiers: list[str],
    dispatched_at: datetime,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Fetch undispatched commands matching this ESP8266 bridge and mark them dispatched."""
    clean_ids = [item for item in bridge_identifiers if item]
    filters = [models.GatewayCommand.bridge_id.is_(None), models.GatewayCommand.bridge_id == ""]
    if clean_ids:
        filters.append(models.GatewayCommand.bridge_id.in_(clean_ids))

    rows = (
        db.query(models.GatewayCommand)
        .filter(models.GatewayCommand.dispatched_at.is_(None), or_(*filters))
        .order_by(models.GatewayCommand.id.asc())
        .limit(limit)
        .all()
    )
    commands: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = json.loads(row.payload_json) if row.payload_json else {
            "mod": row.mod,
            "ch": row.ch,
            "state": row.state,
        }
        item["target"] = row.target
        if row.mac:
            item["mac"] = row.mac
        commands.append(item)
        row.dispatched_at = dispatched_at
    return commands


# Новий ендпоінт для отримання команд від кнопок інтерфейсу (MQTT + черга для ESP8266)
@app.post("/api/v1/control") # Приймає POST запит на керування реле
async def control_relay(
    data: RelayControlRequest,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
): # Отримує дані валідовані за схемою
    _verify_api_key(
        settings.CONTROL_API_KEY,
        x_api_key,
        authorization,
        "Remote relay control is disabled",
    )

    mqtt_sent = False
    topic = f"timcon/{data.agent_id}/control"
    if mqtt_handler.client.is_connected():
        message = json.dumps({data.relay_name: data.state})
        mqtt_handler.client.publish(topic, message)
        mqtt_sent = True

    queued_cmd = None
    gateway_cmd = _build_gateway_command_from_control(data)
    if gateway_cmd is not None:
        queued_cmd = _enqueue_gateway_command(gateway_cmd)

    return {
        "status": "queued" if queued_cmd else "sent",
        "topic": topic,
        "mqtt_sent": mqtt_sent,
        "queued_command": queued_cmd,
    }


@app.post("/api/v1/gateway/commands")
async def queue_gateway_command(
    cmd: GatewayCommandRequest,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """Queue a relay or supported setting command for the ESP8266 gateway."""
    _verify_api_key(
        settings.CONTROL_API_KEY,
        x_api_key,
        authorization,
        "Remote relay control is disabled",
    )
    queued = _enqueue_gateway_command(cmd)
    return {"status": "queued", "command": queued}


@app.get("/api/v1/gateway/commands")
def list_pending_gateway_commands(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """Inspect undispatched commands currently waiting in the ESP8266 queue."""
    _verify_api_key(
        settings.CONTROL_API_KEY,
        x_api_key,
        authorization,
        "Remote relay control is disabled",
    )
    db = SessionLocal()
    try:
        rows = (
            db.query(models.GatewayCommand)
            .filter(models.GatewayCommand.dispatched_at.is_(None))
            .order_by(models.GatewayCommand.id.asc())
            .all()
        )
        return {
            "count": len(rows),
            "commands": [
                dict(
                    {
                        "id": row.id,
                        "bridge_id": row.bridge_id,
                        "target": row.target,
                        "mac": row.mac,
                        "created_at": row.created_at.isoformat() + "Z",
                    },
                    **(
                        json.loads(row.payload_json)
                        if row.payload_json
                        else {
                            "mod": row.mod,
                            "ch": row.ch,
                            "state": row.state,
                        }
                    ),
                )
                for row in rows
            ],
        }
    finally:
        db.close()


def _normalize_telemetry_payload(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """
    Normalize incoming telemetry from either:
    1) ESP8266 Cloud Gateway batch packet (`bridge` + `gateways[]`)
    2) Legacy flat device packet (`device_id` at top level)
    Returns (storage_device_id, normalized_payload_for_storage_and_ui).
    """
    if isinstance(payload.get("gateways"), list):
        bridge_name = str(payload.get("bridge") or "TIMCON-ESP8266-GW").strip()
        bridge_mac = str(payload.get("bridge_mac") or "").strip()
        raw_id = bridge_mac or bridge_name
        if not raw_id or len(raw_id) > 64:
            raw_id = "TIMCON-ESP8266-GW"

        normalized = dict(payload)
        normalized.setdefault("device_id", raw_id)
        normalized.setdefault("bridge", bridge_name)
        if bridge_mac:
            normalized.setdefault("bridge_mac", bridge_mac)
        return raw_id, normalized

    device_id = payload.get("device_id")
    if not isinstance(device_id, str) or not device_id.strip() or len(device_id) > 64:
        raise HTTPException(
            status_code=422,
            detail="device_id or gateways[] must be provided with valid identifiers",
        )
    return device_id.strip(), payload


SENSOR_HISTORY_FIELDS = {
    "b_temp": "C",
    "b_hum": "%",
    "b_pres": "mmHg",
    "b_air": "C",
    "b_floor": "C",
    "b_gaz": "ppm",
    "c_temp": "C",
    "c_hum": "%",
    "c_pres": "hPa",
    "c_f1": "C",
    "c_f2": "C",
    "c_co2": "ppm",
    "c_smoke": "ppm",
    "c_light": "lux",
    "inc_air_temp": "C",
    "inc_tray1_temp": "C",
    "inc_tray2_temp": "C",
    "inc_tray3_temp": "C",
    # Retained so older history queries remain available.
    "inc_egg_temp": "C",
    "inc_water_temp": "C",
    "inc_hum": "%",
    "inc_mq135_raw": "ADC",
    "inc_co2_raw": "ADC",
    "inc_heater_pct": "%",
    "am2120_temp": "C",
    "am2120_hum": "%",
}


def _parse_source_timestamp(payload: dict[str, Any]) -> datetime | None:
    for key in ("source_timestamp", "timestamp", "sent_at", "last_seen"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
            return parsed
        except (TypeError, ValueError):
            continue
    return None


def _store_sensor_history(db, device_id: str, received_at: datetime, payload: dict[str, Any]) -> None:
    gateways = payload.get("gateways")

    if isinstance(gateways, list):
        for gateway in gateways:
            if not isinstance(gateway, dict) or not gateway.get("has_data"):
                continue

            merged = dict(gateway.get("data") or {})
            merged.update(gateway.get("parsed") or {})
            slot = str(gateway.get("slot") or "").strip() or None
            mac = str(gateway.get("observed_mac") or gateway.get("expected_mac") or "").strip() or None
            source_payload = dict(payload)
            source_payload.update(gateway)
            source_payload.update(gateway.get("data") or {})
            source_timestamp = _parse_source_timestamp(source_payload)
            timestamp_quality = "source" if source_timestamp is not None else "received_only"
            measurement_timestamp = source_timestamp or received_at

            for sensor_key, unit in SENSOR_HISTORY_FIELDS.items():
                if sensor_key == "inc_co2_raw" and "inc_mq135_raw" in merged:
                    continue
                value = merged.get(sensor_key)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    db.add(models.SensorReading(
                        timestamp=measurement_timestamp,
                        received_at=received_at,
                        source_timestamp=source_timestamp,
                        timestamp_quality=timestamp_quality,
                        bridge_id=device_id,
                        slot=slot,
                        mac=mac,
                        sensor_key=sensor_key,
                        value=float(value),
                        unit=unit,
                    ))
        return

    for sensor_key, unit in SENSOR_HISTORY_FIELDS.items():
        if sensor_key == "inc_co2_raw" and "inc_mq135_raw" in payload:
            continue
        value = payload.get(sensor_key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            source_timestamp = _parse_source_timestamp(payload)
            timestamp_quality = "source" if source_timestamp is not None else "received_only"
            measurement_timestamp = source_timestamp or received_at
            db.add(models.SensorReading(
                timestamp=measurement_timestamp,
                received_at=received_at,
                source_timestamp=source_timestamp,
                timestamp_quality=timestamp_quality,
                bridge_id=device_id,
                slot="default",
                mac=str(payload.get("mac") or "").strip() or None,
                sensor_key=sensor_key,
                value=float(value),
                unit=unit,
            ))


def _iso_or_empty(dt: Optional[datetime]) -> str:
    return dt.isoformat() + "Z" if dt is not None else ""


def export_telemetry_database_to_csv(
    output_path: str = "telemetry_database_export.csv",
) -> str:
    """Export all telemetry tables from the configured database (Render DB) into a new CSV file."""
    db = SessionLocal()
    try:
        sensor_readings = db.query(models.SensorReading).order_by(models.SensorReading.id.asc()).all()
        device_telemetry = db.query(models.DeviceTelemetry).order_by(models.DeviceTelemetry.id.asc()).all()
        sensor_data = db.query(models.SensorData).order_by(models.SensorData.id.asc()).all()

        fieldnames = [
            "source_table",
            "id",
            "timestamp",
            "received_at",
            "source_timestamp",
            "timestamp_quality",
            "device_or_bridge_id",
            "slot",
            "mac",
            "sensor_key",
            "value",
            "unit",
            "temperature",
            "humidity",
            "pressure",
            "co2",
            "voltage",
            "signal_strength",
            "relay_state",
            "payload",
        ]

        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        with open(output_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()

            for row in sensor_readings:
                writer.writerow({
                    "source_table": "sensor_readings",
                    "id": row.id,
                    "timestamp": _iso_or_empty(row.timestamp),
                    "received_at": _iso_or_empty(row.received_at),
                    "source_timestamp": _iso_or_empty(row.source_timestamp),
                    "timestamp_quality": row.timestamp_quality or "",
                    "device_or_bridge_id": row.bridge_id or "",
                    "slot": row.slot or "",
                    "mac": row.mac or "",
                    "sensor_key": row.sensor_key,
                    "value": row.value,
                    "unit": row.unit or "",
                    "temperature": "",
                    "humidity": "",
                    "pressure": "",
                    "co2": "",
                    "voltage": "",
                    "signal_strength": "",
                    "relay_state": "",
                    "payload": "",
                })

            for row in device_telemetry:
                writer.writerow({
                    "source_table": "device_telemetry",
                    "id": row.id,
                    "timestamp": _iso_or_empty(row.received_at),
                    "received_at": _iso_or_empty(row.received_at),
                    "source_timestamp": "",
                    "timestamp_quality": "received_only",
                    "device_or_bridge_id": row.device_id,
                    "slot": "",
                    "mac": "",
                    "sensor_key": "",
                    "value": "",
                    "unit": "",
                    "temperature": "",
                    "humidity": "",
                    "pressure": "",
                    "co2": "",
                    "voltage": "",
                    "signal_strength": "",
                    "relay_state": "",
                    "payload": row.payload,
                })

            for row in sensor_data:
                writer.writerow({
                    "source_table": "sensor_data",
                    "id": row.id,
                    "timestamp": _iso_or_empty(row.timestamp),
                    "received_at": _iso_or_empty(row.timestamp),
                    "source_timestamp": _iso_or_empty(row.timestamp),
                    "timestamp_quality": "source",
                    "device_or_bridge_id": row.agent_id or "",
                    "slot": "",
                    "mac": "",
                    "sensor_key": "",
                    "value": "",
                    "unit": "",
                    "temperature": row.temperature if row.temperature is not None else "",
                    "humidity": row.humidity if row.humidity is not None else "",
                    "pressure": row.pressure if row.pressure is not None else "",
                    "co2": row.co2 if row.co2 is not None else "",
                    "voltage": row.voltage if row.voltage is not None else "",
                    "signal_strength": row.signal_strength if row.signal_strength is not None else "",
                    "relay_state": row.relay_state or "",
                    "payload": "",
                })

        return output_path
    finally:
        db.close()


def _iter_telemetry_database_csv_rows():
    """Stream all telemetry tables from the configured database (Render DB) as CSV rows."""
    db = SessionLocal()
    try:
        fieldnames = [
            "source_table",
            "id",
            "timestamp",
            "received_at",
            "source_timestamp",
            "timestamp_quality",
            "device_or_bridge_id",
            "slot",
            "mac",
            "sensor_key",
            "value",
            "unit",
            "temperature",
            "humidity",
            "pressure",
            "co2",
            "voltage",
            "signal_strength",
            "relay_state",
            "payload",
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        yield buf.getvalue()
        buf.seek(0)
        buf.truncate(0)

        for row in db.query(models.SensorReading).order_by(models.SensorReading.id.asc()).yield_per(500):
            writer.writerow({
                "source_table": "sensor_readings",
                "id": row.id,
                "timestamp": _iso_or_empty(row.timestamp),
                "received_at": _iso_or_empty(row.received_at),
                "source_timestamp": _iso_or_empty(row.source_timestamp),
                "timestamp_quality": row.timestamp_quality or "",
                "device_or_bridge_id": row.bridge_id or "",
                "slot": row.slot or "",
                "mac": row.mac or "",
                "sensor_key": row.sensor_key,
                "value": row.value,
                "unit": row.unit or "",
                "temperature": "",
                "humidity": "",
                "pressure": "",
                "co2": "",
                "voltage": "",
                "signal_strength": "",
                "relay_state": "",
                "payload": "",
            })
            yield buf.getvalue()
            buf.seek(0)
            buf.truncate(0)

        for row in db.query(models.DeviceTelemetry).order_by(models.DeviceTelemetry.id.asc()).yield_per(200):
            writer.writerow({
                "source_table": "device_telemetry",
                "id": row.id,
                "timestamp": _iso_or_empty(row.received_at),
                "received_at": _iso_or_empty(row.received_at),
                "source_timestamp": "",
                "timestamp_quality": "received_only",
                "device_or_bridge_id": row.device_id,
                "slot": "",
                "mac": "",
                "sensor_key": "",
                "value": "",
                "unit": "",
                "temperature": "",
                "humidity": "",
                "pressure": "",
                "co2": "",
                "voltage": "",
                "signal_strength": "",
                "relay_state": "",
                "payload": row.payload,
            })
            yield buf.getvalue()
            buf.seek(0)
            buf.truncate(0)

        for row in db.query(models.SensorData).order_by(models.SensorData.id.asc()).yield_per(500):
            writer.writerow({
                "source_table": "sensor_data",
                "id": row.id,
                "timestamp": _iso_or_empty(row.timestamp),
                "received_at": _iso_or_empty(row.timestamp),
                "source_timestamp": _iso_or_empty(row.timestamp),
                "timestamp_quality": "source",
                "device_or_bridge_id": row.agent_id or "",
                "slot": "",
                "mac": "",
                "sensor_key": "",
                "value": "",
                "unit": "",
                "temperature": row.temperature if row.temperature is not None else "",
                "humidity": row.humidity if row.humidity is not None else "",
                "pressure": row.pressure if row.pressure is not None else "",
                "co2": row.co2 if row.co2 is not None else "",
                "voltage": row.voltage if row.voltage is not None else "",
                "signal_strength": row.signal_strength if row.signal_strength is not None else "",
                "relay_state": row.relay_state or "",
                "payload": "",
            })
            yield buf.getvalue()
            buf.seek(0)
            buf.truncate(0)
    finally:
        db.close()


@app.get("/api/v1/telemetry/export.csv")
def export_telemetry_csv(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """Export all telemetry tables from the configured database (Render DB) as a CSV file."""
    _verify_api_key(
        settings.TELEMETRY_API_KEY,
        x_api_key,
        authorization,
        "Telemetry export is not configured",
    )
    return StreamingResponse(
        _iter_telemetry_database_csv_rows(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="telemetry_database_export.csv"',
        },
    )


@app.post("/api/v1/telemetry")
async def receive_telemetry(
    payload: dict[str, Any],
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    _verify_api_key(
        settings.TELEMETRY_API_KEY,
        x_api_key,
        authorization,
        "Telemetry upload is not configured",
    )

    device_id, normalized_payload = _normalize_telemetry_payload(payload)

    try:
        payload_json = json.dumps(
            normalized_payload,
            allow_nan=False,
            separators=(",", ":"),
            ensure_ascii=False,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Telemetry must contain valid JSON values") from exc

    received_at = datetime.now(timezone.utc).replace(tzinfo=None)
    bridge_identifiers = [
        device_id,
        str(normalized_payload.get("bridge") or "").strip(),
        str(normalized_payload.get("bridge_mac") or "").strip(),
    ]
    db = SessionLocal()
    try:
        record = db.query(models.DeviceTelemetry).filter_by(device_id=device_id).first()
        if record is None:
            record = models.DeviceTelemetry(device_id=device_id)
            db.add(record)
        record.received_at = received_at
        record.payload = payload_json
        _store_sensor_history(db, device_id, received_at, normalized_payload)
        commands_payload = _pop_pending_gateway_commands(
            db,
            bridge_identifiers=bridge_identifiers,
            dispatched_at=received_at,
        )
        db.commit()
    finally:
        db.close()

    event = {
        "type": "telemetry",
        "received_at": received_at.isoformat() + "Z",
        "data": normalized_payload,
    }
    await manager.broadcast(json.dumps(event, allow_nan=False, ensure_ascii=False))
    return {
        "status": "ok",
        "device_id": device_id,
        "received_at": event["received_at"],
        "commands": commands_payload,
    }

@app.get("/api/v1/telemetry/latest")
def get_latest_telemetry():
    db = SessionLocal()
    try:
        record = db.query(models.DeviceTelemetry).order_by(
            models.DeviceTelemetry.received_at.desc()
        ).first()
        if record is None:
            return {"data": None, "received_at": None}
        return {
            "data": json.loads(record.payload),
            "received_at": record.received_at.isoformat() + "Z",
        }
    finally:
        db.close()


@app.get("/api/v1/telemetry/history")
def get_telemetry_history(
    sensor_key: str,
    slot: Optional[str] = None,
    bridge_id: Optional[str] = None,
    limit: int = 1000,
):
    if sensor_key not in SENSOR_HISTORY_FIELDS:
        raise HTTPException(status_code=422, detail="Unsupported sensor_key")
    if limit < 1 or limit > 10000:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 10000")

    db = SessionLocal()
    try:
        sensor_keys = (
            ("inc_mq135_raw", "inc_co2_raw")
            if sensor_key in ("inc_mq135_raw", "inc_co2_raw")
            else (sensor_key,)
        )
        query = db.query(models.SensorReading).filter(
            models.SensorReading.sensor_key.in_(sensor_keys)
        )
        if slot:
            query = query.filter(models.SensorReading.slot == slot)
        if bridge_id:
            query = query.filter(models.SensorReading.bridge_id == bridge_id)

        records = (
            query.order_by(models.SensorReading.timestamp.desc())
            .limit(limit)
            .all()
        )
        records.reverse()
        return [
            {
                "timestamp": record.timestamp.isoformat() + "Z",
                "value": record.value,
                "unit": SENSOR_HISTORY_FIELDS.get(record.sensor_key, record.unit),
                "slot": record.slot,
                "bridge_id": record.bridge_id,
            }
            for record in records
        ]
    finally:
        db.close()

from app.api.websockets import manager # Імпорт менеджера з'єднань WebSocket
from fastapi import WebSocket # Імпорт класу WebSocket з FastAPI

@app.websocket("/ws/live") # Ендпоінт для постійного WebSocket з'єднання
async def websocket_endpoint(websocket: WebSocket): # Функція обробки сокета
    await manager.connect(websocket) # Реєструємо нове підключення браузера
    try: # Блок відлову помилок з'єднання
        while True: # Цикл підтримки активності сокета
            # Очікуємо на будь-який текст від клієнта (щоб тримати з'єднання відкритим)
            await websocket.receive_text() #
    except Exception: # Спрацьовує при закритті вкладки або обриві зв'язку
        manager.disconnect(websocket) # Видаляємо клієнта зі списку розсилки

@app.post("/api/v1/train") # Ендпоінт для запуску перенавчання моделей аномалій
def trigger_training(): # Функція ініціації навчання
    from app.ml.engine import train_model_from_db # Ледачий імпорт для економії ресурсів
    success, message = train_model_from_db() # Виклик функції навчання
    return {"success": success, "message": message} # Результат навчання користувачу
@app.get("/index.html", response_class=HTMLResponse)
@app.get("/register", response_class=HTMLResponse)
@app.get("/auth", response_class=HTMLResponse)
async def user_portal(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.get("/module_b", response_class=HTMLResponse)
async def module_b(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="dashboard_b.html",
        context={"request": request},
    )

@app.get("/module_c", response_class=HTMLResponse)
async def module_c(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="dashboard_c.html",
        context={"request": request},
    )