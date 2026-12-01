from fastapi import FastAPI # Імпорт основного класу FastAPI для створення додатку
from fastapi.staticfiles import StaticFiles # Імпорт для роботи зі статичними файлами (CSS/JS)
from app.core.config import get_settings # Функція отримання налаштувань проекту
from app.db import models # Імпорт моделей бази даних
from app.db.database import engine # Об'єкт двигуна бази даних SQLAlchemy
from app.mqtt_client import mqtt_handler # Наш обробник MQTT повідомлень
import contextlib # Модуль для створення асинхронних менеджерів контексту
from pydantic import BaseModel # Клас для створення схем валідації вхідних даних
import json # Модуль для роботи з форматом даних JSON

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
    return {"status": "ok", "mqtt": "connected"} # Повертає статус успіху

# Новий ендпоінт для отримання команд від кнопок інтерфейсу
@app.post("/api/v1/control") # Приймає POST запит на керування реле
async def control_relay(data: RelayControlRequest): # Отримує дані валідовані за схемою
    # Формуємо назву топіка MQTT для конкретного модуля
    topic = f"timcon/{data.agent_id}/control" #
    # Перетворюємо стан реле у JSON-повідомлення
    message = json.dumps({data.relay_name: data.state}) #
    # Відправляємо повідомлення в MQTT брокер для агента
    mqtt_handler.client.publish(topic, message) #
    # Повертаємо підтвердження браузеру
    return {"status": "sent", "topic": topic} #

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