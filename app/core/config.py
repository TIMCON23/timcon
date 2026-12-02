from pydantic_settings import BaseSettings
from pydantic import AliasChoices, Field
from functools import lru_cache

class Settings(BaseSettings):
    PROJECT_NAME: str = "TIMCON Server"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Database
    DATABASE_URL: str = "sqlite:///./timcon.db"
    
    # MQTT
    MQTT_BROKER: str = "localhost"
    MQTT_PORT: int = 1883
    MQTT_KEEPALIVE: int = 60
    MQTT_TOPIC_PREFIX: str = "timcon"

    # Authenticates telemetry uploads from ESP8266 gateways / devices.
    TELEMETRY_API_KEY: str = Field(
        default="",
        validation_alias=AliasChoices("TELEMETRY_API_KEY", "TIMCON_API_KEY"),
    )
    # Remote relay control is disabled until a separate key is configured.
    CONTROL_API_KEY: str = ""
    
    # Security
    SECRET_KEY: str = "CHANGE_THIS_IN_PRODUCTION"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    class Config:
        env_file = ".env"

@lru_cache()
def get_settings():
    return Settings()
