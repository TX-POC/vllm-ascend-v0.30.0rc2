# SPDX-License-Identifier: Apache-2.0
"""Connection settings; DDR budget is per vLLM worker, not per TP group."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class KVAFConfig:
    enabled: bool = False
    cpu_address: str = "127.0.0.1:28999"
    cpu_addresses: dict[str, str] = field(default_factory=dict)  # Physical NPU ID -> host:port; overrides cpu_address.
    build_dir: str = ""
    ddr_size_gb: float = 1.0
    logical_history_to_target_ratio: int = 0  # Logical history tokens per Target HBM token slot.
    resident_threshold: int = 0  # 0 keeps fixed Target slots.
    hot_tokens: int = 8192  # Per request/layer; excludes the computed ABC tail.
    physical_group_size: int = 4  # 1: per-layer KV; 4: pack complete native four-layer sharing groups.
    hbm_group_size: int | None = None  # None follows DDR grouping; 4 retains native interleaved HBM with per-layer DDR.
    decode_index_share_group_size: int = 1  # 1: original selection; 4: reuse the group's logical TopK in decode.
    # Legacy name: with group size 4, prefetch each next layer during SFA (1→2, 2→3, 3→4).
    decode_prefetch_second_layer: bool = False
    dual_runtime: bool = False  # AIV owners + AICPU followers, with separate DDR/Put/Get ownership.
    put_interval_steps: int = 32
    put_overlap_steps: int = 8
    npu_core_count: int = 2
    jettys_per_core: int = 2
    batch_get_backend: str | None = None  # Main Get only; None uses AIV + URMA.
    autotune_backends: tuple[str, ...] | None = None  # None tests every supported BatchGet backend.
    decode_backend: str = "batch_get"  # batch_get or li_fetch; fixed for the worker lifetime.
    verify_put: bool = False  # Read back one prefill and one decode block per worker for byte comparison.
    enable_miss_stats: bool = False  # Opt in to LIFetchV2 miss reporting. BatchGet keeps its existing statistics.
    # Derived from the connector, including when the runner copies its config.
    _pd: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.logical_history_to_target_ratio) is not int or self.logical_history_to_target_ratio < 0:
            raise ValueError("KVAF logical_history_to_target_ratio must be a nonnegative integer")
        if self.logical_history_to_target_ratio and not self.resident_threshold:
            raise ValueError("KVAF logical_history_to_target_ratio requires shared HBM pages (resident_threshold > 0)")
        if type(self.resident_threshold) is not int or self.resident_threshold < 0:
            raise ValueError("KVAF resident_threshold must be a nonnegative token count")
        if self.batch_get_backend is not None or self.autotune_backends is not None:
            from .autotune import BACKENDS

            if self.batch_get_backend not in (None, "auto", *BACKENDS):
                raise ValueError("kvaf_config.batch_get_backend must be auto or one of " + ", ".join(BACKENDS))
            candidates = self.autotune_backends
            if candidates is not None:
                if (
                    not isinstance(candidates, (tuple, list))
                    or not candidates
                    or any(not isinstance(name, str) or name not in BACKENDS for name in candidates)
                    or len(set(candidates)) != len(candidates)
                ):
                    raise ValueError(
                        "kvaf_config.autotune_backends must list distinct backends from " + ", ".join(BACKENDS)
                    )
                object.__setattr__(self, "autotune_backends", tuple(candidates))
        if self.decode_backend not in ("batch_get", "li_fetch"):
            raise ValueError("kvaf_config.decode_backend must be batch_get or li_fetch")
        if type(self.enabled) is not bool:
            raise ValueError("kvaf_config.enabled must be true or false")
        if type(self.verify_put) is not bool:
            raise ValueError("kvaf_config.verify_put must be true or false")
        if type(self.enable_miss_stats) is not bool:
            raise ValueError("kvaf_config.enable_miss_stats must be true or false")
        if type(self.physical_group_size) is not int or self.physical_group_size not in (1, 4):
            raise ValueError("kvaf_config.physical_group_size must be 1 or 4")
        if self.hbm_group_size is not None and (
            type(self.hbm_group_size) is not int or self.hbm_group_size not in (1, 4)
        ):
            raise ValueError("kvaf_config.hbm_group_size must be null, 1 or 4")
        if self.physical_group_size == 4 and self.hbm_group_size == 1:
            raise ValueError("Packed four-layer DDR requires hbm_group_size=4 or null")
        if (
            not self._pd
            and self.physical_group_size == 1
            and self.hbm_group_size == 4
            and self.decode_backend == "li_fetch"
            and not self.decode_prefetch_second_layer
        ):
            raise ValueError("Independent DDR with interleaved HBM requires +1 prefetch for li_fetch")
        if type(self.decode_index_share_group_size) is not int or self.decode_index_share_group_size not in (1, 4):
            raise ValueError("kvaf_config.decode_index_share_group_size must be 1 or 4")
        if type(self.decode_prefetch_second_layer) is not bool:
            raise ValueError("kvaf_config.decode_prefetch_second_layer must be true or false")
        if self.decode_prefetch_second_layer and (
            self.physical_group_size != 1 or self.decode_index_share_group_size != 4
        ):
            raise ValueError(
                "decode prefetch requires physical_group_size=1 and decode_index_share_group_size=4"
            )
        if type(self.dual_runtime) is not bool:
            raise ValueError("kvaf_config.dual_runtime must be true or false")
        if self.dual_runtime and (
            self.physical_group_size != 1 or self.decode_index_share_group_size != 4
        ):
            raise ValueError(
                "dual_runtime requires physical_group_size=1 and decode_index_share_group_size=4"
            )
        if self.decode_backend == "li_fetch" and self.decode_index_share_group_size != 1 and not (
            (self.dual_runtime or self._pd) and self.decode_prefetch_second_layer
        ):
            raise ValueError("shared li_fetch requires the +1 prefetch configuration")
        if not isinstance(self.build_dir, str) or (self.enabled and not self.build_dir.strip()):
            raise ValueError("kvaf_config.build_dir must name the KVAF build-npu directory")
        if not isinstance(self.cpu_addresses, dict) or any(
            not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key for key in self.cpu_addresses
        ):
            raise ValueError("kvaf_config.cpu_addresses must map physical NPU IDs (e.g. '4') to host:port")
        for address in (self.cpu_address, *self.cpu_addresses.values()):
            if not isinstance(address, str):
                raise ValueError("KVAF CPU addresses must be host:port strings")
            host, separator, port = address.rpartition(":")
            if not separator or not host or not port.isdigit() or not 0 < int(port) <= 65535:
                raise ValueError("KVAF CPU addresses must be host:port with port in 1..65535")
        if type(self.ddr_size_gb) not in (int, float) or not isfinite(self.ddr_size_gb) or self.ddr_size_gb <= 0:
            raise ValueError("kvaf_config.ddr_size_gb must be finite and positive (per worker)")
        if type(self.hot_tokens) is not int or self.hot_tokens < 8192 or self.hot_tokens % 128:
            raise ValueError("kvaf_config.hot_tokens must be an integer >= 8192 and a multiple of 128")
        for name in ("put_interval_steps", "put_overlap_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"kvaf_config.{name} must be a positive integer")
        # Limits of the pinned KVAF native runtime.
        for name, maximum in (("npu_core_count", 48), ("jettys_per_core", 64)):
            value = getattr(self, name)
            if type(value) is not int or not 0 < value <= maximum:
                raise ValueError(f"kvaf_config.{name} must be an integer in 1..{maximum}")
        if self.dual_runtime and self.npu_core_count > 8:
            raise ValueError("dual_runtime AICPU GatherRead supports npu_core_count in 1..8")

    def abc_tokens(self, max_queries):
        from .layout import BLOCK_SIZE, TAIL

        tokens = TAIL + max_queries * (self.put_interval_steps + self.put_overlap_steps)
        return (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE

    @classmethod
    def from_vllm_config(cls, config: Any) -> "KVAFConfig":
        transfer = getattr(config, "kv_transfer_config", None)
        return cls.from_dict(
            (config.additional_config or {}).get("kvaf_config", {}),
            pd=getattr(transfer, "kv_connector", None) == "PDKVoffloadConnector",
        )

    @classmethod
    def from_dict(cls, values: Any, *, pd: bool = False) -> "KVAFConfig":
        if not isinstance(values, dict):
            raise ValueError("additional_config.kvaf_config must be an object")
        values = values.copy()
        if pd:
            if values.pop("transport", "urma") != "urma":
                raise ValueError("PD KVAF requires URMA")
            # PD receives and publishes DDR pages independently for each layer.
            # Only the D compute buffer may interleave them.
            values.setdefault("physical_group_size", 1)
            values.setdefault("hbm_group_size", 1)
            # Legacy LIFetch V1 settings do not tune LIFetchV2.
            for name, default, minimum, maximum in (
                ("intermediate_fetches", 4, 1, 32), ("prefetch_tokens", 1024, 0, 2048)
            ):
                value = values.pop(name, default)
                if type(value) is not int or not minimum <= value <= maximum:
                    raise ValueError(f"kvaf_config.{name} must be an integer in {minimum}..{maximum}")
        next_layer = values.pop("decode_prefetch_next_layer", False)
        if type(next_layer) is not bool:
            raise ValueError("kvaf_config.decode_prefetch_next_layer must be true or false")
        if next_layer:
            settings = {
                "physical_group_size": 1,
                "decode_index_share_group_size": 4,
                "decode_prefetch_second_layer": True,
                "dual_runtime": not pd,
            }
            if not pd:
                settings["hbm_group_size"] = 4
            for name, required in settings.items():
                if name in values and (type(values[name]) is not type(required) or values[name] != required):
                    raise ValueError(f"decode_prefetch_next_layer requires {name}={required}")
                values[name] = required
        unknown = values.keys() - (cls.__dataclass_fields__.keys() - {"_pd"})
        if unknown:
            raise ValueError(f"Unknown kvaf_config settings: {sorted(unknown)}")
        if values.get("enabled") is True:
            if not pd:
                values.setdefault("resident_threshold", 32 * 1024)
            if values.get("resident_threshold"):
                values.setdefault("logical_history_to_target_ratio", 5)
        return cls(**values, _pd=pd)
