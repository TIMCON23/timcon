from fastapi import FastAPI, Header, HTTPException # Імпорт основних класів FastAPI
from fastapi.staticfiles import StaticFiles # Імпорт для роботи зі статичними файлами (CSS/JS)
from app.core.config import get_settings # Функція отримання налаштувань проекту
from app.db import models # Імпорт моделей бази даних
from app.db.database import engine, SessionLocal # Об'єкти роботи з базою даних
from app.mqtt_client import mqtt_handler # Наш обробник MQTT повідомлень
import contextlib # Модуль для створення асинхронних менеджерів контексту
from pydantic import BaseModel # Клас для створення схем валідації вхідних даних
import json # Модуль для роботи з форматом даних JSON
import hmac
from datetime import datetime, timezone
from typing import Any, Optional

# Схема даних для запиту на керування реле (те, що приходить від кнопок інтерфейсу)
class RelayControlRequest(BaseModel): # Визначаємо структуру JSON-об'єкта команди
    agent_id: str # Ідентифікатор модуля (наприклад, "Module_A")
    relay_name: str # Назва конкретного реле (наприклад, "heater")
    state: str # Бажаний стан ("on" або "off")

settings = get_settings() # Ініціалізуємо змінні налаштувань

# Створення таблиць у базі даних при старті сервера, якщо вони не існують
models.Base.metadata.create_all(bind=engine) #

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

@app.get("/health") # Маршрут для перевірки стану працездатності сервера
def health_check(): # Проста функція перевірки
    mqtt_connected = mqtt_handler.client.is_connected()
    return {"status": "ok", "mqtt": "connected" if mqtt_connected else "disconnected"}

# Новий ендпоінт для отримання команд від кнопок інтерфейсу
@app.post("/api/v1/control") # Приймає POST запит на керування реле
async def control_relay(
    data: RelayControlRequest,
    x_api_key: Optional[str] = Header(default=None),
): # Отримує дані валідовані за схемою
    if not settings.CONTROL_API_KEY:
        raise HTTPException(status_code=503, detail="Remote relay control is disabled")
    if not hmac.compare_digest(x_api_key or "", settings.CONTROL_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")
    # Формуємо назву топіка MQTT для конкретного модуля
    topic = f"timcon/{data.agent_id}/control" #
    # Перетворюємо стан реле у JSON-повідомлення
    message = json.dumps({data.relay_name: data.state}) #
    # Відправляємо повідомлення в MQTT брокер для агента
    mqtt_handler.client.publish(topic, message) #
    # Повертаємо підтвердження браузеру
    return {"status": "sent", "topic": topic} #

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


@app.post("/api/v1/telemetry")
async def receive_telemetry(
    payload: dict[str, Any],
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    if not settings.TELEMETRY_API_KEY:
        raise HTTPException(status_code=503, detail="Telemetry upload is not configured")
    provided_key = _extract_api_key(x_api_key, authorization)
    if not provided_key or not hmac.compare_digest(provided_key, settings.TELEMETRY_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")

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
    db = SessionLocal()
    try:
        record = db.query(models.DeviceTelemetry).filter_by(device_id=device_id).first()
        if record is None:
            record = models.DeviceTelemetry(device_id=device_id)
            db.add(record)
        record.received_at = received_at
        record.payload = payload_json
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
        "commands": [],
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