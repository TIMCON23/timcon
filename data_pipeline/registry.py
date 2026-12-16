from __future__ import annotations

from typing import Any

from data_pipeline.adapters.base import DatasetAdapter
from data_pipeline.adapters.generic_csv import GenericCSVAdapter
from data_pipeline.adapters.pronto import PRONTOAdapter
from data_pipeline.adapters.threew import ThreeWAdapter
from data_pipeline.adapters.timcon_csv import TIMCONCSVAdapter
from data_pipeline.adapters.timcon_txt import TIMCONTXTAdapter
from data_pipeline.adapters.uci270 import UCI270Adapter
from data_pipeline.adapters.uci322 import UCI322Adapter
from data_pipeline.adapters.uci487 import UCI487Adapter


ADAPTERS: dict[str, type[DatasetAdapter]] = {
    "timcon_txt": TIMCONTXTAdapter,
    "timcon_csv": TIMCONCSVAdapter,
    "generic_csv": GenericCSVAdapter,
    "threew_v2": ThreeWAdapter,
    "pronto": PRONTOAdapter,
    "uci322": UCI322Adapter,
    "uci487": UCI487Adapter,
    "uci270": UCI270Adapter,
}


def get_adapter(dataset_id: str) -> DatasetAdapter:
    adapter_type = ADAPTERS.get(dataset_id)
    if adapter_type is None:
        raise KeyError(
            f"Unsupported dataset adapter '{dataset_id}'. "
            f"Available: {', '.join(sorted(ADAPTERS))}"
        )
    return adapter_type()


def available_adapters() -> list[str]:
    return sorted(ADAPTERS)
