@echo off
echo Starting TIMCON Server...
echo Ensure you have Mosquitto running!
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
