from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, ForeignKey, Text
from sqlalchemy.orm import declarative_base
from datetime import datetime

Base = declarative_base()

class SensorData(Base):
    __tablename__ = "sensor_data"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    agent_id = Column(String, index=True)  # Module A, B, C or specific ID
    
    # Common Environmental Metrics
    temperature = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    pressure = Column(Float, nullable=True)
    co2 = Column(Float, nullable=True)
    
    # System Status
    voltage = Column(Float, nullable=True)
    signal_strength = Column(Float, nullable=True)  # RSSI for LoRa/WiFi
    
    # Actuators (stored as JSON string or individual flags if fixed)
    relay_state = Column(String, nullable=True) # e.g. "{"fan": "on", "heater": "off"}"

class AnomalyLog(Base):
    __tablename__ = "anomaly_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    agent_id = Column(String, index=True)
    description = Column(String)
    
    # Scores from Models
    score_isolation_forest = Column(Float, nullable=True)
    score_autoencoder = Column(Float, nullable=True)
    
    is_critical = Column(Boolean, default=False)

class DeviceTelemetry(Base):
    __tablename__ = "device_telemetry"

    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(String(64), unique=True, index=True, nullable=False)
    received_at = Column(DateTime, nullable=False, index=True)
    payload = Column(Text, nullable=False)


class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    received_at = Column(DateTime, nullable=True, index=True)
    source_timestamp = Column(DateTime, nullable=True, index=True)
    timestamp_quality = Column(String(32), nullable=True)
    bridge_id = Column(String(64), nullable=True, index=True)
    slot = Column(String(16), nullable=True, index=True)
    mac = Column(String(32), nullable=True, index=True)
    sensor_key = Column(String(32), nullable=False, index=True)
    value = Column(Float, nullable=False)
    unit = Column(String(16), nullable=True)


class GatewayCommand(Base):
    __tablename__ = "gateway_commands"

    id = Column(Integer, primary_key=True, index=True)
    bridge_id = Column(String(64), nullable=True, index=True)
    target = Column(String(32), nullable=False, default="gw1")
    mac = Column(String(32), nullable=True)
    mod = Column(String(8), nullable=False, default="C")
    ch = Column(Integer, nullable=False)
    state = Column(Integer, nullable=False)
    payload_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    dispatched_at = Column(DateTime, nullable=True, index=True)
