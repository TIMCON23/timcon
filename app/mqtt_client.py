import paho.mqtt.client as mqtt
import json
import logging
from app.core.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)

class MQTTClient:
    def __init__(self):
        # Specify VERSION2 to avoid DeprecationWarning or errors in paho-mqtt 2.x
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            logger.info("Connected to MQTT Broker!")
            # Subscribe to all telemetry topics: timcon/+/telemetry
            topic = f"{settings.MQTT_TOPIC_PREFIX}/+/telemetry"
            client.subscribe(topic)
            logger.info(f"Subscribed to {topic}")
        else:
            logger.error(f"Failed to connect, return code {reason_code}")

    async def process_message(self, payload: dict):
        """Async processing to handle DB and WebSockets"""
        from app.db.database import SessionLocal
        from app.db.models import SensorData
        from app.api.websockets import manager
        from datetime import datetime

        db = SessionLocal()
        try:
            # 1. Parse Data
            # Ensure timestamp exists and is a datetime object
            ts = payload.get('timestamp')
            if not ts:
                payload['timestamp'] = datetime.utcnow()
            elif isinstance(ts, str):
                try:
                    payload['timestamp'] = datetime.fromisoformat(ts)
                except ValueError:
                    payload['timestamp'] = datetime.utcnow() # Fallback

            # 2. Save to DB
            db_data = SensorData(
                agent_id=payload.get("agent_id", "unknown"),
                timestamp=payload['timestamp'],
                temperature=payload.get("temperature"),
                humidity=payload.get("humidity"),
                pressure=payload.get("pressure"),
                co2=payload.get("co2"),
                voltage=payload.get("voltage"),
                signal_strength=payload.get("signal_strength"),
                relay_state=json.dumps(payload.get("relay_state", {})) if isinstance(payload.get("relay_state"), dict) else payload.get("relay_state")
            )
            db.add(db_data)
            db.commit()
            db.refresh(db_data)
            logger.info(f"Saved data for agent {db_data.agent_id}")

            # 3. Broadcast to WebSockets
            await manager.broadcast(json.dumps(payload, default=str))

            # 4. ML Stream Check
            from app.ml.engine import detector
            from app.db.models import AnomalyLog
            
            if detector.is_fitted:
                prediction = detector.predict(payload)
                if prediction.get("combined_alert"):
                    logger.warning(f"Anomaly detected: {prediction}")
                    # Save Anomaly
                    anomaly = AnomalyLog(
                        agent_id=db_data.agent_id,
                        timestamp=db_data.timestamp,
                        description=f"Anomaly: {prediction}",
                        score_isolation_forest=float(prediction.get("isolation_forest", 0)),
                        score_autoencoder=prediction.get("autoencoder_mse", 0.0),
                        is_critical=True
                    )
                    db.add(anomaly)
                    db.commit()
                    # Broadcast Alert
                    alert_payload = {
                        "type": "ALERT",
                        "agent_id": db_data.agent_id,
                        "timestamp": db_data.timestamp,
                        "details": prediction
                    }
                    await manager.broadcast(json.dumps(alert_payload, default=str))

        except Exception as e:
            logger.error(f"Error saving/broadcasting data: {e}")
        finally:
            db.close()

    def on_message(self, client, userdata, msg):
        import asyncio
        try:
            logger.info(f"Received message on {msg.topic}")
            payload = json.loads(msg.payload.decode())
            
            # Use the captured main loop to run the async task safely
            if self.loop and not self.loop.is_closed():
                asyncio.run_coroutine_threadsafe(self.process_message(payload), self.loop)
            else:
                logger.error("Main event loop is not available")

        except Exception as e:
            logger.error(f"Error processing message: {e}")

    def start(self, loop=None):
        self.loop = loop
        try:
            self.client.reconnect_delay_set(min_delay=1, max_delay=30)
            self.client.connect_async(
                settings.MQTT_BROKER,
                settings.MQTT_PORT,
                settings.MQTT_KEEPALIVE,
            )
            self.client.loop_start()
        except Exception as e:
            logger.warning("MQTT unavailable; REST telemetry remains active: %s", e)

    def stop(self):
        self.client.loop_stop()
        self.client.disconnect()

mqtt_handler = MQTTClient()
