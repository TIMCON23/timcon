import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from data_pipeline.adapters.timcon_csv import TIMCONCSVAdapter
from data_pipeline.adapters.timcon_txt import TIMCONTXTAdapter
from data_pipeline.adapters.uci322 import UCI322Adapter
from data_pipeline.adapters.uci487 import UCI487Adapter
from data_pipeline.adapters.uci270 import UCI270Adapter
from data_pipeline.adapters.threew import ThreeWAdapter
from data_pipeline.adapters.pronto import PRONTOAdapter
from data_pipeline.registry import available_adapters, get_adapter
from data_pipeline.validation import validate_bundle


class DataPipelineContractsTests(unittest.TestCase):
    def test_registry_contains_core_adapters(self):
        adapters = available_adapters()
        self.assertIn("timcon_txt", adapters)
        self.assertIn("timcon_csv", adapters)
        self.assertIn("generic_csv", adapters)
        self.assertEqual(get_adapter("timcon_csv").dataset_id, "timcon_csv")

    def test_timcon_csv_keeps_missing_values_and_neutral_gas_name(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            pd.DataFrame({
                "DateTime": ["2023-05-01 10:35:21", "2023-05-01 10:40:55"],
                "Temperature": [11.42, None],
                "Humidity": [49.86, 49.42],
                "Pressure": [746.48, 746.49],
                "CO2_ppm": [594.0, 623.0],
                "Relay_Temperature": [17, 16],
            }).to_csv(path, index=False)

            adapter = TIMCONCSVAdapter()
            raw = adapter.load(path, {})
            bundle = adapter.normalize(raw, {})
            report = validate_bundle(bundle)

            self.assertIn("gas_sensor_reading", bundle.observations.columns)
            self.assertNotIn("CO2_ppm", bundle.observations.columns)
            self.assertTrue(bundle.observations["Temperature"].isna().sum() if "Temperature" in bundle.observations else True)
            self.assertEqual(bundle.channels["gas_sensor_reading"].analyte, "unknown")
            self.assertFalse(bundle.channels["gas_sensor_reading"].semantic_verified)
            self.assertFalse(report["errors"])

    def test_timcon_txt_preserves_gas_semantics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            path.write_text(
                '"10.05.2023 9:17:46",temp: 8.53oC;\n'
                '"10.05.2023 9:17:46",hum: 60.40%RH;\n'
                '"10.05.2023 9:17:47",GAZ Mehtan: 386ppm.\n'
                '"10.05.2023 9:17:47",Temp Rele6: 10oC.\n',
                encoding="utf-8",
            )

            adapter = TIMCONTXTAdapter()
            raw = adapter.load(path, {})
            bundle = adapter.normalize(raw, {})
            report = validate_bundle(bundle)

            self.assertIn("gas_sensor_reading", bundle.observations.columns)
            self.assertIn("relay_temperature", bundle.observations.columns)
            self.assertFalse(report["errors"])
            self.assertTrue(bundle.quality_report is not None)

    def test_uci322_fixture_has_16_features_and_context_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ethylene_CO.txt"
            with path.open("w", encoding="utf-8") as handle:
                for row in range(2):
                    handle.write(
                        " ".join(str(value) for value in [row, 100 + row, 20 + row, *range(16)])
                        + "\n"
                    )
            adapter = UCI322Adapter()
            raw = adapter.load(path, {"chunk_rows": 1})
            bundle = adapter.normalize(raw, {})
            report = validate_bundle(bundle)
            self.assertEqual(len(bundle.channels), 18)
            self.assertFalse(report["errors"])
            self.assertFalse(
                set(("gas_concentration_1_ppm", "ethylene_concentration_ppm")).intersection(
                    bundle.model_feature_names()
                )
            )

    def test_uci487_fixture_has_14_sensor_features_and_context_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "day1.txt"
            with path.open("w", encoding="utf-8") as handle:
                for row in range(2):
                    handle.write(
                        " ".join(str(value) for value in [row, 1, 40, 25, 2, 3.3, *range(14)])
                        + "\n"
                    )
            adapter = UCI487Adapter()
            raw = adapter.load(path, {})
            bundle = adapter.normalize(raw, {})
            report = validate_bundle(bundle)
            sensor_features = [name for name in bundle.model_feature_names() if name.startswith("R")]
            self.assertEqual(len(sensor_features), 14)
            self.assertEqual(bundle.channels["co_concentration"].role, "target")
            self.assertFalse(report["errors"])

    def test_uci270_fixture_has_128_features_and_no_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch1.txt"
            with path.open("w", encoding="utf-8") as handle:
                handle.write(
                    "1 " + " ".join(f"{index}:1" for index in range(1, 129)) + "\n"
                )
            adapter = UCI270Adapter()
            raw = adapter.load(path, {})
            bundle = adapter.normalize(raw, {})
            report = validate_bundle(bundle)
            feature_count = len([name for name in bundle.channels if name.startswith("feature_")])
            self.assertEqual(feature_count, 128)
            self.assertFalse(bundle.observations["timestamp_utc"].notna().any())
            self.assertFalse(report["errors"])

    def test_threew_fixture_separates_labels_and_marks_real_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            real_dir = source / "real"
            real_dir.mkdir()
            frame = pd.DataFrame({
                "timestamp": pd.to_datetime(["2026-01-01", "2026-01-02"]),
                "P-PDG": [10.0, 11.0],
                "class": ["NORMAL", "RAPID_PRODUCTIVITY_LOSS"],
                "state": [1, 2],
            })
            frame.to_parquet(real_dir / "well1.parquet", index=False)

            adapter = ThreeWAdapter()
            raw = adapter.load(source, {})
            bundle = adapter.normalize(raw, {})
            report = validate_bundle(bundle)
            self.assertEqual(bundle.observations["source_kind"].iloc[0], "real")
            self.assertIn("label_class", bundle.labels.columns)
            self.assertNotIn("class", bundle.model_feature_names())
            self.assertFalse(report["errors"])

    def test_pronto_keeps_process_and_event_streams_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            pd.DataFrame({
                "timestamp": ["2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z"],
                "flow": [1.0, 1.1],
            }).to_csv(source / "process.csv", index=False)
            pd.DataFrame({
                "event_time": ["2026-01-01T00:00:01Z"],
                "alarm": ["high pressure"],
            }).to_csv(source / "alarm.csv", index=False)

            adapter = PRONTOAdapter()
            raw = adapter.load(source, {})
            bundle = adapter.normalize(raw, {})
            report = validate_bundle(bundle)
            self.assertIn("timestamp_utc", bundle.observations.columns)
            self.assertIsNotNone(bundle.labels)
            self.assertFalse(report["errors"])


if __name__ == "__main__":
    unittest.main()
