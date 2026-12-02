@echo off
echo Starting TIMCON Server...
echo MQTT is optional; REST telemetry works without a broker.
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
