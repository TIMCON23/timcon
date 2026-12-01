import time
import json
import random
import paho.mqtt.client as mqtt
from datetime import datetime

# Налаштування підключення
BROKER = "localhost"
PORT = 1883
TOPIC_PATTERN = "timcon/{}/telemetry"

# Конфігурація: реле та список назв сенсорів для кожного модуля
# Залишено як в оригіналі, але для Module_A додано специфічні назви реле згідно з Arduino
agent_config = {
    "Module_A": {
        "relays": {"r1": "off", "r2": "off", "r3": "off", "r4": "off", "r5": "off", "r6": "off"},
        "sensors": ["t", "h", "tegg", "tw", "CO2", "pressure", "voltage"]
    },
    "Module_B": {
        "relays": {"pump_1": "off", "pump_2": "off", "valve_main": "off", "fertilizer_mix": "off", "drainage": "off"},
        "sensors": ["soil_moisture", "water_level", "flow_rate", "ph_level", "liquid_temp"]
    },
    "Module_C": {
        "relays": {"light_main": "off", "light_uv": "off", "red_spectrum": "off", "blue_spectrum": "off", "curtain_motor": "off"},
        "sensors": ["lux_level", "uv_index", "spectrum_intensity", "power_consumption", "ambient_temp"]
    }
}

# Поточні стани реле
agent_states = {agent_id: config["relays"].copy() for agent_id, config in agent_config.items()}

def on_connect(client, userdata, flags, rc):
    print(f"Підключено до MQTT з кодом: {rc}")

client = mqtt.Client()
client.on_connect = on_connect
client.connect(BROKER, PORT, 60)
client.loop_start()

print("Симуляція TIMCON запущена...")

try:
    while True:
        for agent_id, config in agent_config.items():
            # 1. Формуємо базовий пакет
            data = {
                "agent_id": agent_id,
                "timestamp": datetime.now().isoformat(),
                "relay_state": agent_states[agent_id]
            }

            # 2. Наповнюємо даними залежно від модуля
            if agent_id == "Module_A":
                # Нова логіка інкубатора згідно структури Incubator
                temp_inc = random.uniform(37.6, 38.0)
                data.update({
                    "t": round(temp_inc, 2),          # температура в інкубаторі
                    "h": round(random.uniform(50.0, 60.0), 2), # вологість
                    "tegg": round(temp_inc - 0.2, 2), # температура яйця
                    "tw": random.randint(28, 34),     # температура води
                    "CO2": random.randint(400, 750),  # рівень CO2
                    "routing": 1,                     # режим (бройлер)
                    "dey": 14,                        # день інкубації
                    "number": 150,                    # кількість яєць
                    "w": 1,                           # вода в баку (1 - є)
                    "v": 1,                           # мережа 220В (1 - ок)
                    "Si7021": 1,                      # статус сенсора
                    "DS18b20": 1,                     # статус шини
                    "RTC_ds1307": 1,                  # статус годинника
                    # Для сумісності з графіками, якщо вони шукають старі назви:
                    "pressure": random.uniform(1000, 1010),
                    "voltage": 220 + random.uniform(-5, 5)
                })
            
            elif agent_id == "Module_B":
                # Оригінальні дані модуля B без змін
                data.update({
                    "soil_moisture": random.uniform(30.0, 70.0),
                    "water_level": random.uniform(20.0, 90.0),
                    "flow_rate": random.uniform(1.0, 10.0),
                    "ph_level": random.uniform(6.5, 7.5),
                    "liquid_temp": random.uniform(18.0, 24.0)
                })
                
            elif agent_id == "Module_C":
                # Оригінальні дані модуля C без змін
                data.update({
                    "lux_level": random.uniform(2000, 8000),
                    "uv_index": random.uniform(0, 5),
                    "spectrum_intensity": random.uniform(10, 100),
                    "power_consumption": random.uniform(100, 400),
                    "ambient_temp": random.uniform(20, 26)
                })

            # 3. Відправка
            payload = json.dumps(data)
            topic = TOPIC_PATTERN.format(agent_id)
            client.publish(topic, payload)
            
            # Логування в термінал тільки для Module_A для перевірки
            if agent_id == "Module_A":
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Module_A: T={data['t']} H={data['h']} Day={data['dey']}")

        time.sleep(5)

except KeyboardInterrupt:
    print("Симуляцію зупинено.")
    client.loop_stop()
    client.disconnect()