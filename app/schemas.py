from pydantic import BaseModel
from datetime import datetime
from typing import Optional, Any

class SensorDataBase(BaseModel):
    agent_id: str
    timestamp: Optional[datetime] = None
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    pressure: Optional[float] = None
    co2: Optional[float] = None
    voltage: Optional[float] = None
    signal_strength: Optional[float] = None
    relay_state: Optional[str] = None # JSON string for flexibility

class SensorDataCreate(SensorDataBase):
    pass

class SensorDataResponse(SensorDataBase):
    id: int
    timestamp: datetime

    class Config:
        from_attributes = True

class AnomalyAlert(BaseModel):
    agent_id: str
    timestamp: datetime
    description: str
    score: float
    is_critical: bool
