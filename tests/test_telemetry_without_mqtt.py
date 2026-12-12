import os
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import create_engine, inspect, text


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_test_dir = tempfile.TemporaryDirectory(prefix="timcon-tests-")
_telemetry_key = "test-telemetry-key"
_control_key = "test-control-key"
os.environ["DATABASE_URL"] = f"sqlite:///{(Path(_test_dir.name) / 'test.db').as_posix()}"
os.environ.pop("TELEMETRY_API_KEY", None)
os.environ["TIMCON_API_KEY"] = _telemetry_key
os.environ["CONTROL_API_KEY"] = _control_key
os.environ["MQTT_BROKER"] = "127.0.0.1"
os.environ["MQTT_PORT"] = "1"

from app.main import (
    GatewayCommandRequest,
    incubator_dashboard,
    get_latest_telemetry,
    health_check,
    mqtt_handler,
    queue_gateway_command,
    receive_telemetry,
    get_telemetry_history,
    settings,
)
from app.db.database import ensure_gateway_command_payload_column
from starlette.requests import Request


def tearDownModule():
    from app.db.database import engine

    engine.dispose()
    _test_dir.cleanup()


class TelemetryWithoutMQTTTests(unittest.TestCase):
    def test_incubator_route_renders_renamed_template(self):
        async def render_page():
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/incubator",
                "raw_path": b"/incubator",
                "query_string": b"",
                "headers": [],
                "server": ("testserver", 80),
                "client": ("testclient", 123),
            }
            return await incubator_dashboard(Request(scope))

        response = asyncio.run(render_page())
        self.assertEqual(response.template.name, "dashboard_incubator.html")
        self.assertIn(b"inc_tray1_temp", response.body)
        self.assertIn(b"inc_mq135_raw", response.body)
        self.assertIn(b"tray-delta", response.body)
        self.assertNotIn(b"data-value=\"inc_egg_temp\"", response.body)

    def test_gateway_incubator_readings_are_stored_in_history(self):
        payload = {
            "bridge": "TIMCON-ESP8266-GW",
            "bridge_mac": "AA:BB:CC:DD:EE:40",
            "gateways": [{
                "slot": "gw2",
                "has_data": True,
                "observed_mac": "AA:BB:CC:DD:EE:42",
                "parsed": {
                    "inc_air_temp": 37.6,
                    "inc_tray1_temp": 37.4,
                    "inc_tray2_temp": 37.5,
                    "inc_tray3_temp": 37.2,
                    "inc_hum": 52.0,
                    "inc_mq135_raw": 1234,
                    "inc_co2_raw": 1234,
                    "inc_heater_pct": 35,
                },
                "data": {
                    "stm32_online": True,
                    "inc_water_temp": 28.5,
                    "am2120_temp": 37.5,
                    "am2120_hum": 51.5,
                },
            }],
        }

        asyncio.run(receive_telemetry(
            payload,
            authorization=f"Bearer {_telemetry_key}",
        ))

        for sensor_key, expected_value, expected_unit in (
            ("inc_air_temp", 37.6, "C"),
            ("inc_tray1_temp", 37.4, "C"),
            ("inc_tray2_temp", 37.5, "C"),
            ("inc_tray3_temp", 37.2, "C"),
            ("inc_hum", 52.0, "%"),
            ("inc_mq135_raw", 1234.0, "ADC"),
            ("inc_co2_raw", 1234.0, "ADC"),
            ("inc_heater_pct", 35.0, "%"),
            ("inc_water_temp", 28.5, "C"),
            ("am2120_temp", 37.5, "C"),
            ("am2120_hum", 51.5, "%"),
        ):
            history = get_telemetry_history(
                sensor_key=sensor_key,
                slot="gw2",
                bridge_id="AA:BB:CC:DD:EE:40",
            )
            self.assertEqual(len(history), 1, sensor_key)
            self.assertEqual(history[0]["value"], expected_value, sensor_key)
            self.assertEqual(history[0]["unit"], expected_unit, sensor_key)

    def test_legacy_mq135_field_remains_queryable(self):
        payload = {
            "device_id": "legacy-incubator",
            "inc_co2_raw": 789,
        }

        asyncio.run(receive_telemetry(
            payload,
            authorization=f"Bearer {_telemetry_key}",
        ))

        history = get_telemetry_history(
            sensor_key="inc_mq135_raw",
            slot="default",
            bridge_id="legacy-incubator",
        )
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["value"], 789.0)
        self.assertEqual(history[0]["unit"], "ADC")

    def test_gateway_sensor_history_is_queryable(self):
        payload = {
            "bridge": "TIMCON-ESP8266-GW",
            "bridge_mac": "AA:BB:CC:DD:EE:20",
            "sent_at": "2026-12-02T12:00:00Z",
            "gateways": [{
                "slot": "gw1",
                "has_data": True,
                "observed_mac": "AA:BB:CC:DD:EE:21",
                "parsed": {
                    "c_temp": 21.5,
                    "c_hum": 46.0,
                    "c_pres": 1012.3,
                    "c_light": 180,
                },
            }],
        }

        asyncio.run(receive_telemetry(
            payload,
            authorization=f"Bearer {_telemetry_key}",
        ))

        history = get_telemetry_history(
            sensor_key="c_temp",
            slot="gw1",
            bridge_id="AA:BB:CC:DD:EE:20",
        )
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["value"], 21.5)
        self.assertEqual(history[0]["unit"], "C")
        self.assertEqual(history[0]["slot"], "gw1")

    def test_gateway_post_is_stored_without_mqtt_broker(self):
        payload = {
            "bridge": "TIMCON-ESP8266-GW",
            "bridge_mac": "AA:BB:CC:DD:EE:FF",
            "sent_at": "2026-12-02T12:00:00Z",
            "gateways": [{"slot": "gw1", "has_data": True, "parsed": {"c_temp": 21.5}}],
        }

        async def submit_without_broker():
            mqtt_handler.start(loop=asyncio.get_running_loop())
            try:
                await receive_telemetry(
                    payload,
                    authorization=f"Bearer {_telemetry_key}",
                )
                queued = await queue_gateway_command(
                    GatewayCommandRequest(
                        bridge_id="AA:BB:CC:DD:EE:FF",
                        target="gw1",
                        mac="AA:BB:CC:DD:EE:01",
                        mod="C",
                        ch=1,
                        state=1,
                    ),
                    authorization=f"Bearer {_control_key}",
                )
                response = await receive_telemetry(
                    payload,
                    authorization=f"Bearer {_telemetry_key}",
                )
                health = health_check()
            finally:
                mqtt_handler.stop()
            return queued, response, get_latest_telemetry(), health

        self.assertEqual(settings.TELEMETRY_API_KEY, _telemetry_key)
        queued, response, latest, health = asyncio.run(submit_without_broker())
        self.assertEqual(queued["status"], "queued")
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["device_id"], "AA:BB:CC:DD:EE:FF")
        self.assertEqual(
            response["commands"],
            [{"target": "gw1", "mod": "C", "ch": 1, "state": 1, "mac": "AA:BB:CC:DD:EE:01"}],
        )
        self.assertEqual(latest["data"]["gateways"], payload["gateways"])
        self.assertEqual(health["status"], "ok")

    def test_module_b_veranda_temperature_settings_are_dispatched(self):
        payload = {
            "bridge": "TIMCON-ESP8266-GW",
            "bridge_mac": "AA:BB:CC:DD:EE:30",
            "gateways": [{"slot": "gw1", "has_data": True}],
        }

        async def submit_settings():
            for setting, value in (("min_temp", -5.5), ("max_temp", 28.0)):
                await queue_gateway_command(
                    GatewayCommandRequest(
                        bridge_id="AA:BB:CC:DD:EE:30",
                        target="gw1",
                        mac="AA:BB:CC:DD:EE:31",
                        kind="setting",
                        mod="B",
                        setting=setting,
                        value=value,
                    ),
                    authorization=f"Bearer {_control_key}",
                )
            return await receive_telemetry(
                payload,
                authorization=f"Bearer {_telemetry_key}",
            )

        response = asyncio.run(submit_settings())
        self.assertEqual(
            response["commands"],
            [
                {
                    "kind": "setting",
                    "mod": "B",
                    "setting": "min_temp",
                    "value": -5.5,
                    "target": "gw1",
                    "mac": "AA:BB:CC:DD:EE:31",
                },
                {
                    "kind": "setting",
                    "mod": "B",
                    "setting": "max_temp",
                    "value": 28.0,
                    "target": "gw1",
                    "mac": "AA:BB:CC:DD:EE:31",
                },
            ],
        )

    def test_module_b_veranda_temperature_setting_rejects_invalid_range(self):
        async def submit_invalid_setting():
            await queue_gateway_command(
                GatewayCommandRequest(
                    target="gw1",
                    kind="setting",
                    mod="B",
                    setting="min_temp",
                    value=-20.5,
                ),
                authorization=f"Bearer {_control_key}",
            )

        with self.assertRaises(HTTPException) as error:
            asyncio.run(submit_invalid_setting())
        self.assertEqual(error.exception.status_code, 422)

    def test_module_c_setting_is_dispatched_through_telemetry(self):
        payload = {
            "bridge": "TIMCON-ESP8266-GW",
            "bridge_mac": "AA:BB:CC:DD:EE:10",
            "gateways": [{"slot": "gw1", "has_data": True}],
        }

        async def submit_setting():
            queued = await queue_gateway_command(
                GatewayCommandRequest(
                    bridge_id="AA:BB:CC:DD:EE:10",
                    target="gw1",
                    mac="AA:BB:CC:DD:EE:11",
                    kind="setting",
                    mod="C",
                    setting="max_t_air",
                    value=24.5,
                ),
                authorization=f"Bearer {_control_key}",
            )
            response = await receive_telemetry(
                payload,
                authorization=f"Bearer {_telemetry_key}",
            )
            return queued, response

        queued, response = asyncio.run(submit_setting())
        self.assertEqual(queued["status"], "queued")
        self.assertEqual(
            response["commands"],
            [
                {
                    "kind": "setting",
                    "mod": "C",
                    "setting": "max_t_air",
                    "value": 24.5,
                    "target": "gw1",
                    "mac": "AA:BB:CC:DD:EE:11",
                }
            ],
        )

    def test_unsupported_setting_is_rejected(self):
        async def submit_setting():
            await queue_gateway_command(
                GatewayCommandRequest(
                    target="gw1",
                    kind="setting",
                    mod="C",
                    setting="wifi_password",
                    value=1,
                ),
                authorization=f"Bearer {_control_key}",
            )

        with self.assertRaises(HTTPException) as error:
            asyncio.run(submit_setting())
        self.assertEqual(error.exception.status_code, 422)

    def test_existing_gateway_command_table_is_migrated(self):
        legacy_engine = create_engine("sqlite:///:memory:")
        try:
            with legacy_engine.begin() as connection:
                connection.execute(
                    text("CREATE TABLE gateway_commands (id INTEGER PRIMARY KEY)")
                )
            ensure_gateway_command_payload_column(legacy_engine)
            columns = {
                column["name"]
                for column in inspect(legacy_engine).get_columns("gateway_commands")
            }
            self.assertIn("payload_json", columns)
        finally:
            legacy_engine.dispose()


if __name__ == "__main__":
    unittest.main()
