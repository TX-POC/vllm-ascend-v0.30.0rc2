# SPDX-License-Identifier: Apache-2.0
"""Native Scheduler reuse, external Runner allocation and feature-off contracts."""

import ast
import importlib
import importlib.util
import logging
import sys
import unittest
from enum import Enum
from pathlib import Path
from threading import RLock
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from tests.ut.kvaf import test_adapter as helpers

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = helpers.PACKAGE.__name__
CONFIG = importlib.import_module(f"{PACKAGE}.pd.config")


def config(*, producer=False, tp=1, dp=16, rank=0):
    return NS(
        kv_transfer_config=NS(
            kv_connector="PDKVoffloadConnector",
            kv_role="kv_producer" if producer else "kv_consumer",
            is_kv_producer=producer,
            is_kv_consumer=not producer,
            engine_id="engine",
            kv_port=31000,
            kv_connector_extra_config={"decode_endpoints": ["10.0.0.3:31000", "10.0.0.4:31008"]} if producer else {},
        ),
        parallel_config=NS(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            data_parallel_rank=rank,
            worker_cls=CONFIG.WORKER_CLASS,
        ),
        speculative_config=NS(method="deepseek_mtp", num_speculative_tokens=3, draft_model_config=None),
        model_config=NS(max_model_len=4096, hf_config=NS(model_type="glm_moe_dsa"), is_hybrid=False),
        cache_config=NS(enable_prefix_caching=False),
        scheduler_config=NS(max_num_seqs=2),
        additional_config={"kvaf_config": {"enabled": not producer, "build_dir": "/kvaf/build-pd"}},
    )


def module(name, **attributes):
    result = ModuleType(name)
    result.__dict__.update(attributes)
    return result


def load_file(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


class Role(Enum):
    SCHEDULER = 0
    WORKER = 1


class RequestStatus(Enum):
    FINISHED_STOPPED = 0
    FINISHED_LENGTH_CAPPED = 1
    FINISHED_ABORTED = 2


class Base:
    def __init__(self, **kwargs):
        self._connector_metadata = None

    def bind_connector_metadata(self, metadata):
        self._connector_metadata = metadata

    def _get_connector_metadata(self):
        return self._connector_metadata

    def has_connector_metadata(self):
        return self._connector_metadata is not None


def load_scheduler():
    base = module(
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        KVConnectorMetadata=object,
        KVConnectorBase_V1=Base,
        KVConnectorRole=Role,
        SupportsHMA=type("HMA", (), {}),
    )
    modules = {base.__name__: base}
    definitions = {
        "vllm.config": dict(VllmConfig=object),
        "vllm.logger": dict(logger=logging.getLogger("vllm")),
        "vllm.utils.math_utils": dict(round_down=lambda value, size: value // size * size),
        "vllm.utils.network_utils": dict(get_ip=lambda: "127.0.0.1"),
        "vllm.v1.kv_cache_interface": dict(KVCacheConfig=object),
        "vllm.v1.request": dict(RequestStatus=RequestStatus),
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context": dict(
            DSparkContextDescriptor=NS, resident_mla_context_group_ids=lambda _: ()
        ),
        "vllm_ascend.spec_decode.dspark_utils": dict(get_dspark_aux_layer_ids=lambda _: ()),
    }
    modules.update({name: module(name, **values) for name, values in definitions.items()})
    modules["httpx"] = module("httpx")
    with patch.dict(sys.modules, modules):
        protocol = load_file(
            "pd_native_protocol_for_ut", "vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h/protocol.py"
        )
        slots = load_file(
            "pd_native_slots_for_ut", "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/copy_sfa_topk_slots.py"
        )
        modules["vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol"] = protocol
        modules["vllm_ascend.distributed.kv_transfer.sparse_kv_offload.copy_sfa_topk_slots"] = slots
        with patch.dict(sys.modules, modules):
            native = load_file(
                "pd_native_scheduler_for_ut", "vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h/scheduler.py"
            )
            modules["vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler"] = native
            with patch.dict(sys.modules, modules):
                scheduler = importlib.import_module(f"{PACKAGE}.pd.scheduler")
                connector = importlib.import_module(f"{PACKAGE}.pd.connector")
    return scheduler, native, connector


SCHEDULER, NATIVE, CONNECTOR = load_scheduler()


class TestPDConfig(unittest.TestCase):
    def test_colocated_prefill_limit_preserves_native_pd_scheduling(self):
        path = ROOT / "vllm_ascend/patch/platform/patch_balance_schedule.py"
        tree = ast.parse(path.read_text())
        helpers = ast.Module(
            body=[
                node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_limit_kvaf_prefill"
            ],
            type_ignores=[],
        )
        namespace = {}
        exec(compile(helpers, str(path), "exec"), namespace)
        uses_limit = namespace["_limit_kvaf_prefill"]
        config = NS(additional_config={"kvaf_config": {"enabled": True}}, kv_transfer_config=None)
        self.assertTrue(uses_limit(config))
        config.kv_transfer_config = NS(kv_connector="PDKVoffloadConnector")
        self.assertFalse(uses_limit(config))
        config.additional_config = {}
        self.assertFalse(uses_limit(config))

    def test_control_backlog_is_bounded_and_configured_on_consumers_only(self):
        value = config()
        self.assertEqual(CONFIG.PDConfig.from_vllm(value).control_backlog, 128)
        for backlog in (1, 64, 4096):
            value.kv_transfer_config.kv_connector_extra_config = {"control_backlog": backlog}
            self.assertEqual(CONFIG.PDConfig.from_vllm(value).control_backlog, backlog)
        for backlog in (True, False, None, "128", 128.0, 0, -1, 4097):
            value.kv_transfer_config.kv_connector_extra_config = {"control_backlog": backlog}
            with self.subTest(backlog=backlog), self.assertRaisesRegex(ValueError, "control_backlog"):
                CONFIG.PDConfig.from_vllm(value)
        value = config(producer=True)
        self.assertEqual(CONFIG.PDConfig.from_vllm(value).control_backlog, 128)
        value.kv_transfer_config.kv_connector_extra_config["control_backlog"] = 128
        with self.assertRaisesRegex(ValueError, "D consumers only"):
            CONFIG.PDConfig.from_vllm(value)

    def test_compute_interleaving_is_consumer_only_and_independent_of_prefetch(self):
        consumer = config()
        options = consumer.additional_config["kvaf_config"]
        for prefetch in (False, True):
            options["decode_prefetch_next_layer"] = prefetch
            for width in (None, 1, 4):
                options.pop("hbm_group_size", None)
                if width is not None:
                    options["hbm_group_size"] = width
                CONFIG.PDConfig.from_vllm(consumer)
                parsed = CONFIG.KVAFConfig.from_vllm_config(consumer)
                self.assertEqual((parsed.hbm_group_size, parsed.physical_group_size), (width or 1, 1))
                self.assertIs(parsed.decode_prefetch_second_layer, prefetch)
        options.update(decode_prefetch_next_layer=False, physical_group_size=4)
        with self.assertRaisesRegex(ValueError, "per-layer DDR"):
            CONFIG.PDConfig.from_vllm(consumer)
        producer = config(producer=True)
        producer.additional_config["kvaf_config"]["hbm_group_size"] = 4
        with self.assertRaisesRegex(ValueError, "D consumers only"):
            CONFIG.PDConfig.from_vllm(producer)

    def test_lifetch_is_opt_in_on_d_and_preserves_per_layer_ddr(self):
        consumer = config()
        self.assertEqual(CONFIG.KVAFConfig.from_vllm_config(consumer).decode_backend, "batch_get")
        consumer.model_config.hf_text_config = NS(index_n_heads=32)
        consumer.cache_config.cache_dtype = "fp8"
        consumer.attention_config = NS(indexer_kv_dtype="fp8")
        options = consumer.additional_config["kvaf_config"]
        options.update(decode_backend="li_fetch", batch_get_backend="auto", autotune_backends=["aiv", "gather_read"])
        for width in (1, 4):
            for prefetch in (False, True):
                options.update(hbm_group_size=width, decode_prefetch_next_layer=prefetch)
                CONFIG.PDConfig.from_vllm(consumer)
                parsed = CONFIG.KVAFConfig.from_vllm_config(consumer)
                self.assertEqual((parsed.decode_backend, parsed.hbm_group_size), ("li_fetch", width))
                self.assertEqual(parsed.physical_group_size, 1)
                self.assertFalse(parsed.dual_runtime)
                self.assertIs(parsed.decode_prefetch_second_layer, prefetch)
        self.assertFalse(CONFIG.PDConfig.from_vllm(consumer).optimize_pd_decode_pipeline)
        consumer.kv_transfer_config.kv_connector_extra_config["optimize_pd_decode_pipeline"] = True
        options.pop("batch_get_backend")
        options.update(transport_backend="auto", autotune_backends=["aiv_direct", "aiv_gather"], jettys_per_core=1)
        self.assertTrue(CONFIG.PDConfig.from_vllm(consumer).optimize_pd_decode_pipeline)
        parsed = CONFIG.KVAFConfig.from_vllm_config(consumer)
        self.assertEqual(parsed.main_transport, "auto")
        self.assertEqual(parsed.autotune_backends, ("aiv_direct", "aiv_gather"))
        producer = config(producer=True)
        producer.kv_transfer_config.kv_connector_extra_config["optimize_pd_decode_pipeline"] = True
        with self.assertRaisesRegex(ValueError, "D consumers only"):
            CONFIG.PDConfig.from_vllm(producer)
        del producer.kv_transfer_config.kv_connector_extra_config["optimize_pd_decode_pipeline"]
        producer.additional_config["kvaf_config"]["decode_backend"] = "li_fetch"
        with self.assertRaisesRegex(ValueError, "D consumers only"):
            CONFIG.PDConfig.from_vllm(producer)
        for obj, name, invalid, message in (
            (consumer.speculative_config, "num_speculative_tokens", 4, "four queries"),
            (consumer.scheduler_config, "max_num_seqs", 33, "max_num_seqs"),
            (consumer.model_config.hf_text_config, "index_n_heads", 64, "32 index heads"),
            (consumer.attention_config, "indexer_kv_dtype", "int8", "fp8"),
        ):
            with patch.object(obj, name, invalid), self.assertRaisesRegex(ValueError, message):
                CONFIG.PDConfig.from_vllm(consumer)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            CONFIG.KVAFConfig.from_dict({"_pd": True})
        with self.assertRaisesRegex(ValueError, "prefetch"):
            CONFIG.KVAFConfig.from_dict(dict(decode_backend="li_fetch", physical_group_size=1, hbm_group_size=4))

    def test_replay_optimization_is_explicit_and_consumer_only(self):
        consumer = config()
        self.assertFalse(CONFIG.PDConfig.from_vllm(consumer).optimize_decode_replay)
        extra = consumer.kv_transfer_config.kv_connector_extra_config
        for enabled in (False, True):
            extra["optimize_decode_replay"] = enabled
            parsed = CONFIG.PDConfig.from_vllm(consumer)
            self.assertIs(parsed.optimize_decode_replay, enabled)
            self.assertFalse(parsed.optimize_replay_graph)
            self.assertFalse(parsed.first_token_sparse_get)
        with patch.dict(extra, optimize_replay_graph=True):
            with self.assertRaisesRegex(ValueError, "first_token_sparse_get"):
                CONFIG.PDConfig.from_vllm(consumer)
            extra["first_token_sparse_get"] = True
            self.assertTrue(CONFIG.PDConfig.from_vllm(consumer).optimize_replay_graph)
            with patch.object(consumer.model_config, "is_hybrid", True), self.assertRaisesRegex(ValueError, "GLM"):
                CONFIG.PDConfig.from_vllm(consumer)
        for invalid in ("true", 1, None):
            extra["optimize_decode_replay"] = invalid
            with self.assertRaisesRegex(ValueError, "optimize_decode_replay must be a boolean"):
                CONFIG.PDConfig.from_vllm(consumer)
        producer = config(producer=True)
        producer.kv_transfer_config.kv_connector_extra_config["optimize_decode_replay"] = True
        with self.assertRaisesRegex(ValueError, "D consumers only"):
            CONFIG.PDConfig.from_vllm(producer)

    def test_cross_layer_pull_is_opt_in_on_both_roles(self):
        for producer in (False, True):
            value = config(producer=producer)
            self.assertFalse(CONFIG.PDConfig.from_vllm(value).cross_layer_pull)
            extra = value.kv_transfer_config.kv_connector_extra_config
            extra["cross_layer_pull"] = True
            self.assertTrue(CONFIG.PDConfig.from_vllm(value).cross_layer_pull)
            extra["cross_layer_pull"] = "true"
            with self.assertRaisesRegex(ValueError, "cross_layer_pull must be a boolean"):
                CONFIG.PDConfig.from_vllm(value)

    def test_cpu_pull_batch_layers_requires_request_mode_on_both_roles(self):
        for producer in (False, True):
            value = config(producer=producer)
            extra = value.kv_transfer_config.kv_connector_extra_config
            self.assertEqual(CONFIG.PDConfig.from_vllm(value).cpu_pull_batch_layers, 1)
            extra["cpu_pull_batch_layers"] = 1
            self.assertFalse(CONFIG.PDConfig.from_vllm(value).request_level_transfer)
            for invalid in (False, True, 0, -1, 3, 8, 2.0, "4", None):
                with self.subTest(producer=producer, invalid=invalid):
                    extra["cpu_pull_batch_layers"] = invalid
                    with self.assertRaisesRegex(ValueError, "cpu_pull_batch_layers"):
                        CONFIG.PDConfig.from_vllm(value)
            extra["cpu_pull_batch_layers"] = 4
            with self.assertRaisesRegex(ValueError, "requires request_level_transfer"):
                CONFIG.PDConfig.from_vllm(value)
            extra["request_level_transfer"] = True
            if producer:
                with patch.dict(extra, push_contiguous_slab=False), self.assertRaisesRegex(ValueError, "slab"):
                    CONFIG.PDConfig.from_vllm(value)
            else:
                with self.assertRaisesRegex(ValueError, "cpu_pull_batch_layers"):
                    CONFIG.PDConfig.from_vllm(value)
                extra["optimize_cpu_pull_pipeline"] = True
                for flag in (
                    "optimize_cpu_pull_lane",
                    "optimize_cpu_pull_fence_elision",
                    "optimize_cpu_pull_deferred_publish",
                ):
                    with patch.dict(extra, {flag: False}), self.assertRaisesRegex(ValueError, flag):
                        CONFIG.PDConfig.from_vllm(value)
                extra.update(
                    cpu_pull_prepare_depth=2, cpu_pull_reserve_batch_layers=8, cpu_pull_publish_batch_layers=16
                )
            for width in (2, 4):
                extra["cpu_pull_batch_layers"] = width
                parsed = CONFIG.PDConfig.from_vllm(value)
                self.assertEqual(parsed.cpu_pull_batch_layers, width)
                if producer:
                    self.assertTrue(parsed.push_contiguous_slab)
                    self.assertEqual(parsed.push_chunk_min_tokens, {"tokens": "full", "layers": 1})
                else:
                    self.assertEqual(
                        (parsed.cpu_pull_reserve_batch_layers, parsed.cpu_pull_publish_batch_layers), (8, 16)
                    )

    def test_decode_priority_pull_requires_a_d_consumer_with_cross_layer_pull(self):
        consumer = config()
        self.assertFalse(CONFIG.PDConfig.from_vllm(consumer).decode_priority_pull)
        extra = consumer.kv_transfer_config.kv_connector_extra_config
        extra["decode_priority_pull"] = True
        with self.assertRaisesRegex(ValueError, "requires cross_layer_pull"):
            CONFIG.PDConfig.from_vllm(consumer)
        extra["cross_layer_pull"] = True
        self.assertTrue(CONFIG.PDConfig.from_vllm(consumer).decode_priority_pull)
        extra["decode_priority_pull"] = 1
        with self.assertRaisesRegex(ValueError, "decode_priority_pull must be a boolean"):
            CONFIG.PDConfig.from_vllm(consumer)
        producer = config(producer=True)
        producer.kv_transfer_config.kv_connector_extra_config.update(cross_layer_pull=True, decode_priority_pull=True)
        with self.assertRaisesRegex(ValueError, "belongs on D consumers only"):
            CONFIG.PDConfig.from_vllm(producer)

    def test_push_optimizations_are_opt_in_and_role_scoped(self):
        producer, consumer = config(producer=True), config()
        self.assertFalse(CONFIG.PDConfig.from_vllm(consumer).optimize_cpu_pull)
        defaults = CONFIG.PDConfig.from_vllm(producer)
        self.assertFalse(defaults.optimize_push_dispatch)
        self.assertEqual(defaults.push_chunk_min_tokens, 0)
        send = producer.kv_transfer_config.kv_connector_extra_config
        receive = consumer.kv_transfer_config.kv_connector_extra_config
        send.update(optimize_push_dispatch=True, push_chunk_min_tokens=8192)
        with self.assertRaisesRegex(ValueError, "cross_layer_pull"):
            CONFIG.PDConfig.from_vllm(producer)
        send.update(npu_hbm_push=True, cross_layer_pull=True)
        self.assertEqual(CONFIG.PDConfig.from_vllm(producer).push_chunk_min_tokens, 8192)
        for value in (-128, 129, 128.0, False):
            with (
                self.subTest(value=value),
                patch.dict(send, push_chunk_min_tokens=value),
                self.assertRaisesRegex(ValueError, "push_chunk_min_tokens"),
            ):
                CONFIG.PDConfig.from_vllm(producer)
        receive.update(npu_hbm_push=True, cross_layer_pull=True, optimize_cpu_pull=True)
        with self.assertRaisesRegex(ValueError, "requires optimize_push_receive"):
            CONFIG.PDConfig.from_vllm(consumer)
        receive["optimize_push_receive"] = True
        self.assertTrue(CONFIG.PDConfig.from_vllm(consumer).optimize_cpu_pull)
        self.assertFalse(CONFIG.PDConfig.from_vllm(consumer).optimize_cpu_pull_prepare)
        with patch.dict(receive, optimize_cpu_pull_prepare=True):
            with self.assertRaisesRegex(ValueError, "decode_compute_priority"):
                CONFIG.PDConfig.from_vllm(consumer)
            receive["decode_compute_priority"] = True
            self.assertTrue(CONFIG.PDConfig.from_vllm(consumer).optimize_cpu_pull_prepare)
        receive["optimize_push_dispatch"] = True
        send["optimize_cpu_pull"] = True
        with self.assertRaisesRegex(ValueError, "P producers only"):
            CONFIG.PDConfig.from_vllm(consumer)
        with self.assertRaisesRegex(ValueError, "D consumers only"):
            CONFIG.PDConfig.from_vllm(producer)

    def test_push_mtp_host_sync_is_opt_in_for_push_producers(self):
        option = "npu_hbm_push_mtp_host_sync"
        producer = config(producer=True)
        self.assertFalse(CONFIG.PDConfig.from_vllm(producer).npu_hbm_push_mtp_host_sync)
        extra = producer.kv_transfer_config.kv_connector_extra_config
        extra[option] = True
        with self.assertRaisesRegex(ValueError, "requires npu_hbm_push"):
            CONFIG.PDConfig.from_vllm(producer)
        extra["npu_hbm_push"] = True
        self.assertTrue(CONFIG.PDConfig.from_vllm(producer).npu_hbm_push_mtp_host_sync)
        extra[option] = 1
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            CONFIG.PDConfig.from_vllm(producer)
        consumer = config()
        consumer.kv_transfer_config.kv_connector_extra_config.update(npu_hbm_push=True, **{option: True})
        with self.assertRaisesRegex(ValueError, "P producer"):
            CONFIG.PDConfig.from_vllm(consumer)

    def test_final_contribution_fast_path_is_opt_in_on_d_only(self):
        option = "final_contribution_fast_path"
        consumer = config()
        self.assertFalse(CONFIG.PDConfig.from_vllm(consumer).final_contribution_fast_path)
        consumer.kv_transfer_config.kv_connector_extra_config[option] = True
        self.assertTrue(CONFIG.PDConfig.from_vllm(consumer).final_contribution_fast_path)
        consumer.kv_transfer_config.kv_connector_extra_config[option] = 1
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            CONFIG.PDConfig.from_vllm(consumer)
        producer = config(producer=True)
        producer.kv_transfer_config.kv_connector_extra_config[option] = True
        with self.assertRaisesRegex(ValueError, "belongs on D consumers only"):
            CONFIG.PDConfig.from_vllm(producer)

    def test_cpu_and_fullmesh_eids_resolve_by_physical_device_independently(self):
        value = config()
        cpu, raw = "1" * 32, "2" * 32
        value.kv_transfer_config.kv_connector_extra_config = {
            "cpu_eids": {"4": cpu},
            "npu_eids": {"4": raw, "7": "3" * 32},
        }
        parsed = CONFIG.PDConfig.from_vllm(value)
        self.assertEqual(parsed.eids(4), (cpu, raw))
        self.assertEqual(parsed.eids(0), ("", ""))
        self.assertEqual(parsed.eids(7), ("", "3" * 32))

    def test_invalid_per_card_eid_is_rejected_before_runtime_creation(self):
        value = config()
        value.kv_transfer_config.kv_connector_extra_config = {"npu_eids": {"04": "2" * 32}}
        with self.assertRaisesRegex(ValueError, "physical NPU ID"):
            CONFIG.PDConfig.from_vllm(value)

    def test_original_production_and_temporary_topologies_use_same_entry(self):
        for producer, tp, dp in ((True, 8, 2), (False, 1, 16), (True, 4, 1), (False, 1, 4)):
            CONFIG.PDConfig.from_vllm(config(producer=producer, tp=tp, dp=dp))

    def test_explicit_connector_worker_and_backend_are_required(self):
        value = config()
        value.kv_transfer_config.kv_connector = "SfaRemoteD2HConnector"
        with self.assertRaisesRegex(ValueError, "explicitly"):
            CONFIG.PDConfig.from_vllm(value)
        value = config()
        value.parallel_config.worker_cls = "auto"
        with self.assertRaisesRegex(ValueError, "worker-cls"):
            CONFIG.PDConfig.from_vllm(value)
        value = config(producer=True)
        value.additional_config = {}
        with self.assertRaisesRegex(ValueError, "build_dir"):
            CONFIG.PDConfig.from_vllm(value)

    def test_native_mtp_and_d_prefix_rules_are_preserved(self):
        for producer, widths in ((True, (1, 3)), (False, (2, 3, 4, 5))):
            for width in widths:
                with self.subTest(producer=producer, width=width):
                    value = config(producer=producer)
                    value.speculative_config.num_speculative_tokens = width
                    CONFIG.PDConfig.from_vllm(value)
        value = config()
        value.cache_config.enable_prefix_caching = True
        with self.assertRaisesRegex(ValueError, "prefix"):
            CONFIG.PDConfig.from_vllm(value)
        value = config()
        value.speculative_config.num_speculative_tokens = 0
        with self.assertRaisesRegex(ValueError, "MTP"):
            CONFIG.PDConfig.from_vllm(value)
        value = config(producer=True)
        value.cache_config.enable_prefix_caching = True
        value.speculative_config.enforce_eager = True
        value.additional_config["c8_enable_reshape_optim"] = False
        with self.assertRaisesRegex(ValueError, "eager MTP1"):
            CONFIG.PDConfig.from_vllm(value)
        value.speculative_config.num_speculative_tokens = 1
        CONFIG.PDConfig.from_vllm(value)

    def test_source_reuse_is_opt_in_for_native_glm_push_only(self):
        value = config(producer=True, tp=2, dp=4)
        self.assertFalse(CONFIG.PDConfig.from_vllm(value).optimize_source_reuse)
        extra = value.kv_transfer_config.kv_connector_extra_config
        extra.update(optimize_source_reuse=1)
        with self.assertRaisesRegex(ValueError, "boolean"):
            CONFIG.PDConfig.from_vllm(value)
        extra.update(optimize_source_reuse=True, cross_layer_pull=True)
        with self.assertRaisesRegex(ValueError, "npu_hbm_push"):
            CONFIG.PDConfig.from_vllm(value)
        extra.update(npu_hbm_push=True)
        with self.assertRaisesRegex(ValueError, "eager MTP1"):
            CONFIG.PDConfig.from_vllm(value)
        value.speculative_config.num_speculative_tokens = 1
        value.speculative_config.enforce_eager = True
        value.additional_config["c8_enable_reshape_optim"] = False
        for prefix in (False, True):
            value.cache_config.enable_prefix_caching = prefix
            self.assertTrue(CONFIG.PDConfig.from_vllm(value).optimize_source_reuse)
        consumer = config()
        consumer.kv_transfer_config.kv_connector_extra_config.update(optimize_source_reuse=True)
        with self.assertRaisesRegex(ValueError, "P producers only"):
            CONFIG.PDConfig.from_vllm(consumer)

    def test_idle_reuse_and_push_pipeline_are_independent_producer_options(self):
        for option, requires in (
            ("optimize_idle_source_reuse", "optimize_source_reuse"),
            ("optimize_push_pipeline", "optimize_push_dispatch"),
            ("optimize_push_scheduler", "optimize_push_pipeline"),
            ("optimize_push_completion", "optimize_push_scheduler"),
            ("optimize_push_window", "optimize_push_scheduler"),
        ):
            with self.subTest(option=option):
                value = config(producer=True, tp=2, dp=4)
                value.speculative_config.num_speculative_tokens = 1
                value.speculative_config.enforce_eager = True
                value.additional_config["c8_enable_reshape_optim"] = False
                extra = value.kv_transfer_config.kv_connector_extra_config
                extra.update(npu_hbm_push=True, cross_layer_pull=True)
                if requires == "optimize_push_scheduler":
                    extra.update(optimize_push_dispatch=True, optimize_push_pipeline=True)
                if requires == "optimize_push_pipeline":
                    extra["optimize_push_dispatch"] = True
                self.assertFalse(getattr(CONFIG.PDConfig.from_vllm(value), option))
                extra[option] = 1
                with self.assertRaisesRegex(ValueError, "boolean"):
                    CONFIG.PDConfig.from_vllm(value)
                extra[option] = True
                with self.assertRaisesRegex(ValueError, requires):
                    CONFIG.PDConfig.from_vllm(value)
                extra[requires] = True
                self.assertTrue(getattr(CONFIG.PDConfig.from_vllm(value), option))
                consumer = config()
                consumer.kv_transfer_config.kv_connector_extra_config[option] = True
                with self.assertRaisesRegex(ValueError, "P producers only"):
                    CONFIG.PDConfig.from_vllm(consumer)

    def test_unknown_flags_and_missing_full_mesh_fail_before_sdk_loading(self):
        value = config(producer=True)
        value.kv_transfer_config.kv_connector_extra_config = {}
        with self.assertRaisesRegex(ValueError, "all D"):
            CONFIG.PDConfig.from_vllm(value)
        value.kv_transfer_config.kv_connector_extra_config = {"typo": True}
        with self.assertRaisesRegex(ValueError, "unknown"):
            CONFIG.PDConfig.from_vllm(value)


class TestConnectorHooks(unittest.TestCase):
    def test_push_starts_with_decode_priority_pull_configured(self):
        value = config(rank=8)
        value.kv_transfer_config.kv_connector_extra_config = {"npu_hbm_push": True, "decode_priority_pull": True}
        connector = CONNECTOR.PDKVoffloadConnector(value, Role.WORKER)
        runtime = NS(compute_done=Mock(), npu_pull_admission=None)
        connector.worker = NS(runtime=runtime, start=Mock())

        connector.start_pd_control()

        runtime.compute_done.record.assert_called_once_with()
        connector.worker.start.assert_called_once_with()

    def test_consumer_passes_control_settings_to_listener_after_native_warmup(self):
        value = config(rank=8)
        value.kv_transfer_config.kv_connector_extra_config = {"control_backlog": 64}
        connector = CONNECTOR.PDKVoffloadConnector(value, Role.WORKER)
        connector.register_kv_caches({})
        runtime = NS(lock=RLock(), compute_done=Mock(), wait_compute=Mock(), listen_hbm=Mock(return_value={}))
        receiver_module = importlib.import_module(f"{PACKAGE}.pd.receiver")
        modules = {
            "vllm.distributed": module("vllm.distributed", get_tensor_model_parallel_rank=lambda: 0),
            "vllm.platforms": module(
                "vllm.platforms", current_platform=NS(visible_device_id_to_physical_device_id=lambda device: device)
            ),
            "vllm.utils.network_utils": module("vllm.utils.network_utils", get_ip=lambda: "127.0.0.1"),
            "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol": module(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol",
                get_external_request_id=lambda req: req,
            ),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(torch, "npu", NS(current_device=lambda: 0), create=True),
            patch.object(receiver_module, "ControlServer") as control,
        ):
            connector.bind_pd_backend(
                sdk=Mock(), runtime=runtime, memories={}, writer=Mock(), pool=Mock(), draft_limit=None
            )
            self.addCleanup(connector.shutdown)
            control.assert_not_called()
            runtime.listen_hbm.assert_not_called()
            connector.start_pd_control()
            control.assert_called_once_with("127.0.0.1", 31008, connector.worker.dispatch, timeout=120.0, backlog=64)
            connector.shutdown()

    def test_sender_owner_is_retained_when_initialization_raises(self):
        connector = CONNECTOR.PDKVoffloadConnector(config(producer=True, tp=8), Role.WORKER)
        connector.register_kv_caches({})
        sender_module = importlib.import_module(f"{PACKAGE}.pd.sender")
        worker = Mock()
        failure = RuntimeError("source initialization failed")

        def initialize():
            self.assertIs(connector.worker, worker)
            raise failure

        worker.initialize.side_effect = initialize
        modules = {
            "vllm.distributed": module("vllm.distributed", get_tensor_model_parallel_rank=lambda: 0),
            "vllm.platforms": module(
                "vllm.platforms", current_platform=NS(visible_device_id_to_physical_device_id=lambda device: device)
            ),
            "vllm.utils.network_utils": module("vllm.utils.network_utils", get_ip=lambda: "127.0.0.1"),
            "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol": module(
                "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol",
                get_external_request_id=lambda req: req,
            ),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(torch, "npu", NS(current_device=lambda: 0), create=True),
            patch.object(sender_module, "Sender", return_value=worker),
            self.assertRaises(RuntimeError) as raised,
        ):
            connector.bind_pd_backend(sdk=Mock(), runtime=None, memories={}, writer=None, pool=None, draft_limit=None)
        self.assertIs(raised.exception, failure)
        self.assertIs(connector.worker, worker)
        connector.shutdown()
        worker.close.assert_called_once()

    def test_registration_is_two_phase_and_profiling_does_not_require_sdk(self):
        connector = CONNECTOR.PDKVoffloadConnector(config(), Role.WORKER)
        self.assertIsNone(connector.worker)
        connector.on_kv_cache_written("m")
        connector.register_kv_caches({"m": object()})
        with self.assertRaisesRegex(RuntimeError, "repeat"):
            connector.register_kv_caches({})

    def test_consumer_seeds_native_metadata_and_returns_request_level_completion(self):
        connector = CONNECTOR.PDKVoffloadConnector(config(), Role.WORKER)
        connector.worker = Mock()
        connector.worker.get_finished.return_value = {"r"}
        connector.worker.get_errors.return_value = {5}
        connector._external_id = lambda value: value
        seed = SCHEDULER.ReceiveRequest("a1", 129, ((3, 4),))
        connector.bind_connector_metadata(SCHEDULER.ReceiveMetadata({"r": seed}))
        connector.start_load_kv(None)
        connector.worker.seed.assert_called_once_with("r", "r", seed)
        self.assertEqual(connector.get_finished({"old"}), (set(), {"r"}))
        connector.worker.release.assert_called_once_with({"old"})
        self.assertEqual(connector.get_block_ids_with_load_errors(), {5})

    def test_producer_binds_before_forward_and_reuses_native_write_and_finalize_hooks(self):
        connector = CONNECTOR.PDKVoffloadConnector(config(producer=True, tp=8, dp=2), Role.WORKER)
        connector.worker = Mock()
        connector._layer_names = ("m",)
        metadata = NS(requests={}, generations={})
        connector.bind_connector_metadata(metadata)
        connector.worker.bind.assert_called_once_with(metadata)
        connector.on_kv_cache_written("m")
        connector.worker.written.assert_called_once_with("m")
        connector.wait_for_layer_reuse(0)
        connector.worker.wait_layer.assert_called_once_with("m")
        connector.wait_for_save()
        connector.worker.finalize.assert_called_once()


class TestNativeSchedulers(unittest.TestCase):
    def setUp(self):
        self.cache = NS(
            kv_cache_groups=[
                NS(kv_cache_spec=NS(block_size=128), layer_names=[name])
                for name in ("main", "indexer", "mtp", "mtp_indexer")
            ]
        )
        self.consumer = SCHEDULER.ConsumerScheduler(config(), True, self.cache)
        self.addCleanup(self.consumer.shutdown)

    @staticmethod
    def request(req_id="r"):
        return NS(
            request_id=req_id,
            prompt_token_ids=list(range(300)),
            all_token_ids=list(range(300)),
            num_computed_tokens=0,
            max_tokens=1,
            kv_transfer_params={"do_remote_prefill": True, "metaserver": "http://proxy"},
        )

    def allocate(self, request):
        groups = ([3, 2, 5], [7, 4, 1], [1, 2, 3], [5, 4, 3])
        with patch.object(NATIVE.SFAPDRD2HScheduler, "_submit_metaserver_request") as submit:
            self.consumer.update_state_after_alloc(request, NS(get_block_ids=lambda: groups), 300)
        return groups, submit.call_args.kwargs["message"]

    def test_native_proxy_rendezvous_carries_generation_and_all_cache_groups(self):
        request = self.request()
        groups, message = self.allocate(request)
        self.assertEqual(message["remote_tp_size"], 1)
        self.assertEqual(message["remote_cached_tokens"], 0)
        metadata = self.consumer.build_connector_meta(None)
        self.assertEqual(metadata.requests["r"].blocks, tuple(tuple(group) for group in groups))
        self.assertEqual(metadata.requests["r"].generation, message["kvaf_generation"])
        self.assertFalse(self.consumer._dspark_context_groups)
        self.assertIsNone(self.consumer._copy_sfa_slot_allocator)

    def test_cancellation_defers_native_blocks_until_receive_report(self):
        request = self.request()
        groups, _ = self.allocate(request)
        self.assertEqual(self.consumer.request_finished_all_groups(request, groups), (True, None))
        self.assertIn("r", self.consumer._pd_requests)
        self.consumer.update_connector_output(NS(finished_recving={"r"}))
        self.assertNotIn("r", self.consumer._pd_requests)

    def test_target_page_admission_releases_after_deferred_receive_completion(self):
        value = config()
        value.additional_config["kvaf_config"].update(resident_threshold=512, logical_history_to_target_ratio=5)
        self.cache.num_blocks = 1 + 70 * len(self.cache.kv_cache_groups) * 5
        self.consumer = SCHEDULER.ConsumerScheduler(value, True, self.cache)
        self.addCleanup(self.consumer.shutdown)
        short, long = self.request("short"), self.request("long")
        short.num_prompt_tokens, long.num_prompt_tokens = len(short.prompt_token_ids), len(long.prompt_token_ids)
        long.max_tokens = 1024
        groups, _ = self.allocate(short)
        output = NS(finished_req_ids=set(), preempted_req_ids=set())
        binding = self.consumer.build_connector_meta(output).hbm_bindings["short"]
        self.assertEqual(binding, (True, (1, 2, 3)))
        self.assertEqual(self.consumer.get_num_new_matched_tokens(long, 0), (None, False))

        self.assertEqual(self.consumer.request_finished_all_groups(short, groups), (True, None))
        self.assertEqual(self.consumer.get_num_new_matched_tokens(long, 0), (None, False))
        self.consumer.update_connector_output(NS(finished_recving={"short"}))
        self.assertEqual(self.consumer.get_num_new_matched_tokens(long, 0), (300, True))
        self.allocate(long)
        resident, pages = self.consumer.build_connector_meta(output).hbm_bindings["long"]
        self.assertFalse(resident)
        self.assertEqual(len(pages), 69)

    def test_pending_receivers_share_native_max_sequence_admission(self):
        for req_id in ("a", "b"):
            self.allocate(self.request(req_id))
        self.assertEqual(self.consumer.get_num_new_matched_tokens(self.request("c"), 0), (None, False))

    def test_global_dp_rank_controls_worker_port_on_both_hosts(self):
        for rank in (0, 7, 8, 15):
            consumer = SCHEDULER.ConsumerScheduler(config(rank=rank), True, self.cache)
            self.addCleanup(consumer.shutdown)
            self.assertEqual(consumer.side_channel_port, 31000 + rank)

    def test_producer_reuses_native_chunks_and_holds_blocks_until_sdk_ack(self):
        request = self.request()
        _, request.kv_transfer_params = self.allocate(request)
        producer = SCHEDULER.ProducerScheduler(config(producer=True, tp=8, dp=2), self.cache, "P")
        producer.update_state_after_alloc(request, NS(get_block_ids=lambda: ([1, 2, 3],) * 4), 0)
        output = NS(
            scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
            scheduled_new_reqs=[NS(req_id="r", num_computed_tokens=0)],
            scheduled_spec_decode_tokens={},
            num_scheduled_tokens={"r": 300},
        )
        metadata = producer.build_connector_meta(output)
        self.assertTrue(metadata.requests["r"].chunk_finish)
        self.assertEqual(metadata.generations["r"], request.kv_transfer_params["kvaf_generation"])
        self.assertEqual(producer.request_finished_all_groups(request, ([1, 2, 3],) * 4), (True, None))

    def test_producer_cancellation_before_first_forward_is_not_lost(self):
        request = self.request()
        _, request.kv_transfer_params = self.allocate(request)
        producer = SCHEDULER.ProducerScheduler(config(producer=True, tp=8, dp=2), self.cache, "P")
        producer.update_state_after_alloc(request, NS(get_block_ids=lambda: ([1, 2, 3],) * 4), 0)
        self.assertTrue(producer.request_finished_all_groups(request, ([],) * 4)[0])
        output = NS(
            scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
            scheduled_new_reqs=[],
            scheduled_spec_decode_tokens={},
            num_scheduled_tokens={},
        )
        self.assertIn("r", producer.build_connector_meta(output).cancellations)

    def test_p_prefix_cache_publishes_only_after_send_and_reuses_all_planes(self):
        value = config(producer=True)
        value.model_config.max_model_len = 512
        producer = SCHEDULER.ProducerScheduler(value, self.cache, "P")
        blocks = NS(get_block_ids=lambda: ([1, 2, 3],) * 4)
        cache_blocks = Mock()
        manager = NS(
            get_computed_blocks=Mock(return_value=(blocks, 256, 0)),
            truncate_computed_blocks=Mock(return_value="trimmed"),
            coordinator=NS(cache_blocks=cache_blocks),
        )
        producer.bind_kv_cache_manager(manager)

        request = self.request()
        _, request.kv_transfer_params = self.allocate(request)
        request.resumable, request.num_preemptions = False, 0
        request.cache_salt, request.block_hashes = "tenant", [b"old"]
        request.update_block_hashes = Mock()
        request.num_prompt_tokens = len(request.prompt_token_ids)
        producer.on_new_request(request)
        request.update_block_hashes.assert_called_once()
        self.assertEqual(request.block_hashes, [])
        self.assertEqual(manager.get_computed_blocks(request), ("trimmed", 128, 0))
        manager.truncate_computed_blocks.assert_called_once_with(blocks, 128)

        near_limit = self.request("long")
        near_limit.prompt_token_ids = list(range(512))
        near_limit.kv_transfer_params = {"do_remote_decode": True}
        near_limit.resumable, near_limit.cache_salt, near_limit.block_hashes = False, "tenant", []
        near_limit.update_block_hashes = Mock()
        producer.on_new_request(near_limit)
        self.assertNotEqual(request.cache_salt, near_limit.cache_salt)
        self.assertEqual(manager.get_computed_blocks(near_limit), (blocks, 256, 0))

        manager.coordinator.cache_blocks(request, 300)
        producer.update_state_after_alloc(request, blocks, 0)
        metadata = producer.build_connector_meta(
            NS(
                scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
                scheduled_new_reqs=[NS(req_id="r", num_computed_tokens=128)],
                scheduled_spec_decode_tokens={},
                num_scheduled_tokens={"r": 172},
            )
        )
        self.assertEqual(metadata.requests["r"].local_transed_tokens, 0)
        self.assertTrue(metadata.requests["r"].chunk_finish)
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        self.assertEqual(producer.request_finished_all_groups(request, blocks.get_block_ids()), (True, None))
        cache_blocks.assert_not_called()
        producer.update_connector_output(NS(finished_sending={"r"}))
        producer.update_connector_output(NS(finished_sending={"r"}))
        cache_blocks.assert_called_once_with(request, 256)

        request.status = RequestStatus.FINISHED_ABORTED
        producer.update_state_after_alloc(request, blocks, 0)
        producer.request_finished_all_groups(request, blocks.get_block_ids())
        producer.update_connector_output(NS(finished_sending={"r"}))
        cache_blocks.assert_called_once()


class NativeRunnerBoundary:
    def _get_layer_kv_cache_specs(self, config):
        return self.specs

    def _allocate_int8_cache_tensor(self, size, alignment):
        return torch.zeros(size, dtype=torch.int8)

    def _reshape_kv_cache_tensors(self, cache, raw):
        result = {}
        for name, views in raw.items():
            if hasattr(self.specs[name], "sfa_dcp_replicated_indexer_size"):
                result[name] = (views[0].view(8, 128, 1, 128), views[1].view(torch.float32).view(8, 128, 1, 1))
            else:
                result[name] = (views[0].view(-1, 128, 1, 656),)
        return result


class TestExternalRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modules = {
            "vllm_ascend.worker.model_runner_v1": module("runner", NPUModelRunner=NativeRunnerBoundary),
            "vllm.distributed.kv_transfer": module(
                "transfer", get_kv_transfer_group=lambda: None, has_kv_transfer_group=lambda: False
            ),
            "vllm.platforms": module("platforms", current_platform=NS()),
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise_cache_layout": module(
                "reuse", get_layerwise_reuse_config=lambda _: None
            ),
        }
        with patch.dict(sys.modules, modules):
            cls.runner_module = importlib.import_module(f"{PACKAGE}.pd.runner")
            cls.runner_type = cls.runner_module.PDKVModelRunner

    def runner(self, *, decode):
        runner = self.runner_type.__new__(self.runner_type)
        runner.specs = {
            name: NS(block_size=128, page_size_bytes=128 * (132 if "idx" in name else 656))
            for name in ("m", "idx", "m2", "draft", "draft_idx")
        }
        for name in ("idx", "draft_idx"):
            runner.specs[name].sfa_dcp_replicated_indexer_size = 1
        runner.compilation_config = NS(
            static_forward_context={
                "m": NS(impl=NS(runtime_has_indexer=True, indexer=NS(k_cache=NS(prefix="idx"), num_cache_tensors=2))),
                "m2": NS(impl=NS(runtime_has_indexer=False)),
                "draft": NS(
                    impl=NS(runtime_has_indexer=True, indexer=NS(k_cache=NS(prefix="draft_idx"), num_cache_tensors=2))
                ),
            }
        )
        runner.kvaf_target_layer_names = {"m", "m2"} if decode else set()
        runner.drafter = NS(attn_layer_names=("draft", "draft_idx"))
        runner.kvaf_cache_state = (
            NS(
                indices={"m": 0, "m2": 1},
                policy=NS(hot=[torch.zeros(2, 128, 1, 656, dtype=torch.int8) for _ in range(2)]),
                storage={"pd_receive_reservation": None},
            )
            if decode
            else None
        )
        runner.device, runner.max_num_reqs, runner.vllm_config = "cpu", 2, config(producer=not decode)
        runner.pd_memories, runner._pd_indexer_names = {}, {}
        cache = NS(num_blocks=8, kv_cache_groups=[NS(layer_names=[name]) for name in runner.specs])
        return runner, cache

    def test_lifetch_sizes_workspace_before_profiling_without_draft_or_index_layers(self):
        runner, _ = self.runner(decode=True)
        runner.kvaf_cache_state = None
        runner.kv_cache_spec = runner.specs
        runner.pd_config = CONFIG.PDConfig()
        options = {"enabled": True, "build_dir": "/sdk", "decode_backend": "li_fetch"}
        config = CONFIG.KVAFConfig.from_dict(options, pd=True)
        runner.ascend_config = NS(kvaf_config=config)
        runner.num_spec_tokens, runner.max_num_tokens = 2, 128
        runner.model_config = NS(max_model_len=8193, hf_text_config=NS(index_n_heads=32))
        with (
            patch.dict(sys.modules, {"acl": NS(get_soc_name=lambda: "Ascend950DT_9591")}),
            patch("kvip.lidu", new=lambda *args: None, create=True),
            patch.object(torch, "npu", NS(current_device=lambda: 5), create=True),
            patch("kvip.runtime.build.kvaf_build_paths", return_value=("cann", "headers")),
            patch("kvip.runtime.device.query_device_resources", return_value={"effective_aic": 24, "aiv": 48}) as query,
            patch("kvip.adapters.vllm.lifetch_v2.V2Workspace") as allocate,
        ):
            runner._initialize_kvaf_cache_state()
            runner._initialize_kvaf_cache_state()
        pool = runner.kvaf_cache_state
        query.assert_called_once_with("cann", 5)
        binding = allocate.call_args.args[1]
        allocate.assert_called_once_with(torch, binding, pool.policy.fused_setup, 32)
        self.assertIs(binding.pool, pool)
        self.assertEqual(binding.history_capacity, pool.policy.max_history)
        self.assertEqual(pool.policy.fused_setup.soc, "Ascend950DT_9591")
        self.assertEqual(pool.names, ("m", "m2"))
        self.assertEqual(pool.policy.fused_history, 8320)
        self.assertEqual(pool.policy.query_width, 3)
        self.assertGreaterEqual(pool.policy.destinations.shape[1], runner.max_num_reqs * 4)

    def test_d_rejects_old_lifetch_before_long_history_allocation(self):
        from kvip.adapters.vllm import lifetch_v2

        runner, _ = self.runner(decode=True)
        runner.kvaf_cache_state = None
        runner.kv_cache_spec = runner.specs
        options = {"enabled": True, "build_dir": "/sdk", "decode_backend": "li_fetch"}
        runner.ascend_config = NS(kvaf_config=CONFIG.KVAFConfig.from_dict(options, pd=True))
        runner.model_config = NS(max_model_len=524289)
        with (
            patch.object(lifetch_v2, "MAX_HISTORY_TOKENS", 524288, create=True),
            patch.object(self.runner_module, "create_decode_cache") as create,
            self.assertRaisesRegex(ValueError, "524416 history tokens.*pinned KVIP"),
        ):
            runner._initialize_kvaf_cache_state()
        create.assert_not_called()

    def test_d_groups_only_complete_native_runs_and_keeps_receive_planes_distinct(self):
        runner, cache = self.runner(decode=True)
        runner.kvaf_cache_state = None
        runner.kv_cache_spec = runner.specs
        runner.pd_config = CONFIG.PDConfig()
        options = {"enabled": True, "build_dir": "/sdk", "hbm_group_size": 4}
        runner.ascend_config = NS(kvaf_config=CONFIG.KVAFConfig.from_dict(options, pd=True))
        runner.num_spec_tokens, runner.max_num_tokens = 3, 128
        runner.model_config = runner.vllm_config.model_config
        context = runner.compilation_config.static_forward_context
        context["m"].impl.skip_topk = context["m2"].impl.skip_topk = False
        for name in ("m3", "m4", "m5", "m6"):
            context[name] = NS(impl=NS(skip_topk=True))
            runner.specs[name] = runner.specs["m2"]
            cache.kv_cache_groups.append(NS(layer_names=[name]))
        with patch("kvip.lidu", new=lambda *args: None, create=True):
            runner._initialize_kvaf_cache_state()
        pool = runner.kvaf_cache_state
        self.assertEqual(pool.hbm_groups, ((0,), (1, 2, 3, 4), (5,)))
        self.assertEqual(pool.groups, tuple((name,) for name in pool.names))
        raw = runner._allocate_kv_cache_tensors(cache)
        group = ("m2", "m3", "m4", "m5")
        self.assertEqual(len({raw[name][0].data_ptr() for name in group}), 1)
        self.assertEqual(len({runner.pd_memories[name].tensor.data_ptr() for name in group}), 4)
        self.assertNotIn("draft", pool.indices)
        for item in cache.kv_cache_groups:
            item.kv_cache_spec = runner.specs[item.layer_names[0]]
        layouts = self.runner_module.describe_cache_layouts(
            {name: pool.policy.hot[pool.indices[name]] for name in group}, cache, separate_targets=True
        )
        self.assertEqual([layout.layer_names for layout in layouts], [(name,) for name in group])
        self.assertEqual([layout.group_ids for layout in layouts], [(2,), (5,), (6,), (7,)])

    def test_p_uses_one_real_layer_allocation_without_hot_or_tensor_concatenation(self):
        runner, cache = self.runner(decode=False)
        raw = runner._allocate_kv_cache_tensors(cache)
        runner._reshape_kv_cache_tensors(cache, raw)
        memory = runner.pd_memories["m"]
        self.assertEqual(
            {tensor.untyped_storage().data_ptr() for tensor in memory.planes.values()},
            {memory.tensor.untyped_storage().data_ptr()},
        )
        self.assertEqual(memory.planes["main"].shape[0], 8)
        self.assertTrue(memory.offload_main)
        self.assertFalse(runner.pd_memories["draft"].offload_main)

    def test_p_mtp1_uses_one_native_draft_cache_without_requiring_p_mtp3(self):
        runner, cache = self.runner(decode=False)
        runner.vllm_config.speculative_config.num_speculative_tokens = 1
        self.assertIn("draft", runner._allocate_kv_cache_tensors(cache))
        runner.drafter.attn_layer_names = ("m2", "draft", "draft_idx")
        with self.assertRaisesRegex(ValueError, "one packed C8 MTP attention layer"):
            runner._allocate_kv_cache_tensors(cache)

    def test_draft_overlap_requires_eager_native_mtp1_slot_mapping(self):
        class NativeSFA:
            pass

        class NativeSFAIndexerMetadata:
            pass

        class NativeSFAMetadata:
            pass

        class NativeMTP(NS):
            pass

        runner, cache = self.runner(decode=False)
        runner._pd_check_prefill_writes = True
        runner._pd_source_reuse = True
        runner.pd_config = CONFIG.PDConfig(optimize_source_reuse=True, optimize_idle_source_reuse=True)
        runner.attn_groups = [[NS(get_metadata_builder=NativeSFAMetadata)] for _ in cache.kv_cache_groups]
        runner.attn_groups[1] = [NS(get_metadata_builder=NativeSFAIndexerMetadata)]
        runner.pd_memories["draft"] = NS(offload_main=False, groups={"main": 3, "indexer": 4, "scale": 4})
        runner.compilation_config.static_forward_context["draft"].impl = NativeSFA()
        runner.drafter = NativeMTP(
            method="mtp",
            attn_layer_names=("draft", "draft_idx"),
            needs_extra_input_slots=False,
            draft_attn_groups=[NS(get_metadata_builder=NativeSFAMetadata)],
        )
        modules = {
            "vllm_ascend.attention.indexer": module(
                "indexer", AscendSFAIndexerMetadataBuilder=NativeSFAIndexerMetadata
            ),
            "vllm_ascend.attention.sfa_v1": module(
                "sfa", AscendSFAImpl=NativeSFA, AscendSFAMetadataBuilder=NativeSFAMetadata
            ),
            "vllm_ascend.spec_decode.eagle_proposer": module("proposer", AscendEagleProposer=NativeMTP),
        }
        speculative = runner.vllm_config.speculative_config
        with patch.dict(sys.modules, modules):
            for tokens, eager, graph, expected in (
                (3, True, False, None),
                (1, False, False, None),
                (1, True, True, None),
                (1, True, False, 3),
            ):
                with self.subTest(tokens=tokens, eager=eager, graph=graph):
                    speculative.num_speculative_tokens, speculative.enforce_eager = tokens, eager
                    runner.drafter.use_cuda_graph = graph
                    runner._initialize_pd_draft_overlap(cache)
                    self.assertEqual(runner._pd_draft_source_gid, expected)
                    self.assertEqual(runner._pd_allow_idle_dummy, expected is not None)
                    self.assertEqual(runner._pd_allow_idle_graph, expected is not None)
            self.assertEqual(runner._pd_draft_plane_groups, {3, 4})
            runner.attn_groups[1] = [NS(get_metadata_builder=object)]
            runner._initialize_pd_draft_overlap(cache)
            self.assertFalse(runner._pd_allow_idle_graph)

    def test_d_compact_ordinary_tail_and_native_hot_have_distinct_storage(self):
        runner, cache = self.runner(decode=True)
        raw = runner._allocate_kv_cache_tensors(cache)
        runner._reshape_kv_cache_tensors(cache, raw)
        memory = runner.pd_memories["m"]
        self.assertEqual(memory.planes["main"].shape[0], 2)
        self.assertNotEqual(memory.planes["main"].data_ptr(), raw["m"][0].data_ptr())
        self.assertEqual(memory.planes["indexer"].shape[0], 8)
        self.assertEqual(memory.planes["scale"].dtype, torch.float32)
        self.assertEqual(runner.pd_memories["draft"].planes["main"].shape[0], 8)
        self.assertEqual(set(runner.pd_memories["m2"].planes), {"main"})

    def test_d_cache_report_separates_planes_in_one_registered_allocation(self):
        runner, cache = self.runner(decode=True)
        raw = runner._allocate_kv_cache_tensors(cache)
        regions = dict(runner._kvaf_cache_region(t) for name in ("draft", "draft_idx") for t in raw[name])
        self.assertEqual(list(regions.values()), [cache.num_blocks * 128 * width for width in (656, 128, 4)])
        index_bytes = sum(runner._kvaf_cache_region(t)[1] for t in raw["idx"])
        self.assertEqual(index_bytes, cache.num_blocks * 128 * 132)

    def test_d_cache_report_uses_bound_pools_and_pd_page_cost(self):
        runner, _ = self.runner(decode=True)
        key = (656, 128)
        layers = [NS(geometry=key, runtime_key=key) for _ in range(2)]
        policy = NS(resident_threshold=4096, stage_start=129 * 128, slot_capacity=4096)
        writer = NS(groups=layers, slots={key: NS(capacity=512)}, policy=policy)
        runner.kvaf_adapter = NS(writer=writer)
        runner._log_kvaf_cache_layout = Mock()
        with patch.dict(sys.modules, {f"{PACKAGE}.prefix_cache": helpers.load_prefix_module()}):
            for length, direct, cost in ((4096, True, 0), (4096, False, 32), (8193, True, 65)):
                runner.model_config = NS(max_model_len=length)
                runner.pd_config = NS(optimize_resident_direct_push=direct)
                runner._log_pd_cache_layout()
                args, kwargs = runner._log_kvaf_cache_layout.call_args
                self.assertEqual(args[0].logical_pages, 256)
                self.assertEqual(args[0].hbm_pages, 128)
                self.assertEqual(kwargs["ddr_per_request"], cost)

    def test_unsupported_layout_fails_before_registering_any_memory(self):
        runner, cache = self.runner(decode=False)
        runner.specs["m"].page_size_bytes = 128 * 576
        with self.assertRaisesRegex(ValueError, "656-byte"):
            runner._allocate_kv_cache_tensors(cache)
        self.assertFalse(runner.pd_memories)

    def test_async_compute_records_fence_without_synchronizing_each_forward(self):
        runtime_module = importlib.import_module(f"{PACKAGE}.pd.runtime")
        runtime = runtime_module.SerializedRuntime(NS())
        trace = []
        runtime.compute_done = NS(record=lambda: trace.append("record"), synchronize=lambda: trace.append("wait"))
        runner = self.runner_type.__new__(self.runner_type)
        runner.kvaf_adapter = NS(runtimes={(656, 128): runtime})
        self.assertEqual(runner._run_pd_compute(lambda: trace.append("enqueue_graph") or 7), 7)
        self.assertEqual(trace, ["enqueue_graph", "record"])
        with runtime.lock:
            runtime.wait_compute()
        self.assertEqual(trace, ["enqueue_graph", "record", "wait"])

    def test_replay_votes_eager_before_dp_and_does_not_extend_into_decode(self):
        runner = self.runner_type.__new__(self.runner_type)
        runner.is_kv_producer = False
        runner.input_batch = NS(req_ids=["r"])
        runner.requests = {"r": NS(num_prompt_tokens=128, num_tokens=255, num_computed_tokens=127)}
        runner.kvaf_adapter = NS(writer=Mock())
        policy = NS(resident_threshold=0, replay_ends={})
        policy.prefill_end = lambda req: policy.replay_ends.get(req, runner.requests[req].num_prompt_tokens)
        runner.kvaf_cache_state = NS(policy=policy)
        step = NS(preempted_req_ids={"r"}, scheduled_cached_reqs=NS(resumed_req_ids=set()))
        with (
            patch.object(NativeRunnerBoundary, "_update_states", return_value="corrections", create=True),
            patch.object(NativeRunnerBoundary, "_determine_batch_execution_and_padding", create=True) as dispatch,
        ):

            def vote(**kwargs):
                runner._determine_batch_execution_and_padding(count_kvaf_round=True, **kwargs)
                return dispatch.call_args.kwargs.get("force_eager", False)

            runner.pd_config = CONFIG.PDConfig()
            self.assertFalse(vote())
            self.assertEqual(dispatch.call_args.kwargs, {"count_kvaf_round": True})
            self.assertEqual(runner._update_states(step), "corrections")
            runner.kvaf_adapter.writer.release_requests.assert_not_called()
            runner.pd_config = CONFIG.PDConfig(optimize_decode_replay=True)
            self.assertTrue(vote())  # A normal last-token replay also has Decode width.
            self.assertFalse(vote(force_uniform_decode=True))
            self.assertEqual(runner._update_states(step), "corrections")
            runner.kvaf_adapter.writer.release_requests.assert_called_once_with({"r"})
            step.preempted_req_ids = None
            step.scheduled_cached_reqs.resumed_req_ids = {"r"}
            runner._update_states(step)
            runner.requests["r"].num_computed_tokens = 254
            runner.requests["r"].num_tokens = 256
            step.scheduled_cached_reqs.resumed_req_ids.clear()
            runner._update_states(step)
            self.assertTrue(vote())
            runner.requests["r"].num_computed_tokens = 255
            self.assertFalse(vote())
            self.assertTrue(vote(force_eager=True))
            runner.is_kv_producer = True
            runner.requests["r"].num_computed_tokens = 0
            self.assertFalse(vote())

    def test_uniform_remote_replay_uses_native_graph_dispatch_without_forcing_a_graph(self):
        runner = self.runner_type.__new__(self.runner_type)
        runner.is_kv_producer = runner.with_prefill = False
        runner.pd_config = CONFIG.PDConfig(
            first_token_sparse_get=True, optimize_decode_replay=True, optimize_replay_graph=True
        )
        runner.input_batch = NS(req_ids=["new", "decode"])
        runner.requests = {"new": NS(num_computed_tokens=4098), "decode": NS(num_computed_tokens=5000)}
        policy = NS(query_width=4, prefill_end=lambda _: 4099, can_graph_decode=Mock(return_value=True))
        runner.kvaf_cache_state = NS(policy=policy)
        with patch.object(NativeRunnerBoundary, "_determine_batch_execution_and_padding", create=True) as dispatch:

            def vote(tokens=8, **kwargs):
                result = runner._determine_batch_execution_and_padding(
                    num_reqs=2, num_tokens=tokens, max_num_scheduled_tokens=4, count_kvaf_round=True, **kwargs
                )
                self.assertIs(result, dispatch.return_value)
                return dispatch.call_args.kwargs["force_eager"]

            self.assertFalse(vote())
            self.assertTrue(vote(force_eager=True))
            self.assertTrue(vote(tokens=5))
            runner.with_prefill = True
            self.assertTrue(vote())
            runner.with_prefill = False
            policy.can_graph_decode.return_value = False
            self.assertTrue(vote())

    def test_real_decode_keeps_admission_busy_through_sample_and_mtp(self):
        runtime_module = importlib.import_module(f"{PACKAGE}.pd.runtime")
        admission_module = importlib.import_module(f"{PACKAGE}.pd.admission")
        runtime = runtime_module.SerializedRuntime(NS())
        runtime.compute_done = Mock()
        admission = admission_module.NpuPullAdmission(3)
        runtime.npu_pull_admission = admission
        runner = self.runner_type.__new__(self.runner_type)
        runner.kvaf_adapter = NS(runtimes={(656, 128): runtime})
        runner.execute_model_state = None
        runner.is_kv_producer = False
        deadline = admission.deadline(3)
        self.assertTrue(admission.try_acquire(deadline))
        step = NS(total_num_scheduled_tokens=4)

        def forward(runner, output):
            self.assertFalse(admission.try_acquire(deadline))
            runner.execute_model_state = NS(scheduler_output=output)

        def sample(runner):
            runner.execute_model_state = None
            self.assertFalse(admission.try_acquire(deadline))

        with (
            patch.object(NativeRunnerBoundary, "execute_model", forward, create=True),
            patch.object(NativeRunnerBoundary, "sample_tokens", sample, create=True),
            patch.object(admission_module, "DECODE_IDLE_GRACE_SECONDS", 0.0),
        ):
            runner.execute_model(step)
            self.assertFalse(admission.try_acquire(deadline))
            runner.sample_tokens()
            self.assertTrue(admission.try_acquire(deadline))
        self.assertEqual(runtime.compute_done.record.call_count, 2)
        runtime.compute_done.synchronize.assert_not_called()

    def test_compute_exception_still_fences_enqueued_device_work(self):
        runtime_module = importlib.import_module(f"{PACKAGE}.pd.runtime")
        runtime = runtime_module.SerializedRuntime(NS())
        runtime.compute_done = Mock()
        runner = self.runner_type.__new__(self.runner_type)
        runner.kvaf_adapter = NS(runtimes={(656, 128): runtime})
        with self.assertRaisesRegex(RuntimeError, "forward"):
            runner._run_pd_compute(Mock(side_effect=RuntimeError("forward failed after enqueue")))
        runtime.compute_done.record.assert_called_once()
        runtime.compute_done.synchronize.assert_not_called()

    def test_producer_compute_has_no_runtime_fence_or_sdk_work(self):
        runner = self.runner_type.__new__(self.runner_type)
        runner.kvaf_adapter = None
        self.assertEqual(runner._run_pd_compute(lambda: 9), 9)

    def test_prefix_draft_boundary_uses_next_prompt_token_and_skips_near_limit(self):
        runner = self.runner_type.__new__(self.runner_type)
        runner._pd_prefix_enabled = True
        runner._pd_prefix_step_tokens = {"r": 128}
        runner.num_spec_tokens, runner.effective_drafter_max_model_len = 1, 512
        runner.input_batch = NS(
            req_ids=["r"], num_tokens_no_spec=[300], num_reqs=1, num_prompt_tokens=torch.tensor([512]).numpy()
        )
        request = NS(num_computed_tokens=128, get_token_id=lambda position: position)
        self.assertEqual(runner._pd_prefix_fallback_next_token_ids({"r": request}, runner.input_batch), [256])
        self.assertFalse(runner._input_fits_in_drafter(object()))

    def test_prefill_overlap_projects_chunks_to_native_physical_blocks(self):
        runner, cache = self.runner(decode=False)
        runner._allocate_kv_cache_tensors(cache)
        runner.kv_cache_config = cache
        runner.with_prefill = True
        runner.use_async_spec_decode = True
        runner.valid_sampled_token_count_gpu = object()
        runner.prev_positions = NS(np=torch.tensor([0]).numpy())
        runner.prev_num_draft_tokens = NS(np=torch.tensor([0]).numpy())
        runner._pd_prefill_step = NS(total_num_scheduled_tokens=2, num_scheduled_tokens={"r": 2})

        def table(*blocks):
            return NS(
                physical_block_size=128,
                use_hybrid_blocks=False,
                is_circular_group=False,
                num_blocks_per_row=[len(blocks)],
                block_table=NS(np=torch.tensor([blocks]).numpy()),
            )

        runner.input_batch = NS(
            num_reqs=1,
            req_ids=["r"],
            num_computed_tokens_cpu=[127],
            num_prompt_tokens=[512],
            block_table=[table(1, 2), table(3, 4), table(2, 6)],
        )
        self.assertEqual(runner._pd_prefill_write_blocks(2), {0: {1, 2}, 1: {3, 4}, 2: {2, 6}})
        self.assertIsNone(runner._pd_prefill_write_blocks(4))
        runner._pd_source_reuse = True
        self.assertEqual(runner._pd_prefill_write_blocks(4), runner._pd_prefill_write_blocks(2))
        self.assertIsNone(runner._pd_prefill_write_blocks(4, groups=(0,)))
        self.assertIsNone(runner._pd_prefill_write_blocks(1))
        runner.input_batch.block_table[0].num_blocks_per_row = [1]
        self.assertIsNone(runner._pd_prefill_write_blocks(2))
        runner.input_batch.block_table[0].num_blocks_per_row = [2]
        runner.prev_num_draft_tokens.np[0] = 1
        self.assertIsNone(runner._pd_prefill_write_blocks(2))

    def test_prefill_wait_precedes_native_forward_and_cache_updates(self):
        runner = self.runner_type.__new__(self.runner_type)
        runner.is_kv_producer = True
        runner.kvaf_adapter = None
        runner._pd_check_prefill_writes = True
        blocks = {0: {2}}
        runner._pd_prefill_write_blocks = Mock(return_value=blocks)
        calls = []
        connector = NS(wait_for_pd_sources=lambda writes=None: calls.append(("wait", writes)))
        context = NS(cudagraph_runtime_mode=NS(name="NONE"))
        step = NS(
            total_num_scheduled_tokens=128,
            new_block_ids_to_zero=None,
            kv_cache_block_copies=None,
            preempted_req_ids=None,
            scheduled_cached_reqs=NS(resumed_req_ids=set()),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
        )

        def execute(runner, step):
            calls.append("update")
            runner._model_forward(step.total_num_scheduled_tokens)

        with (
            patch.object(self.runner_module, "get_kv_transfer_group", return_value=connector),
            patch.dict(sys.modules, {"vllm.forward_context": module("context", get_forward_context=lambda: context)}),
            patch.object(NativeRunnerBoundary, "execute_model", execute, create=True),
            patch.object(NativeRunnerBoundary, "_model_forward", lambda *args: calls.append("forward"), create=True),
        ):
            runner.execute_model(step)
            self.assertEqual(calls, ["update", ("wait", blocks), "forward"])
            self.assertIsNone(runner._pd_prefill_step)
            calls.clear()
            context.cudagraph_runtime_mode.name = "FULL"
            runner.execute_model(step)
            self.assertEqual(calls, ["update", ("wait", None), "forward"])
            calls.clear()
            step.new_block_ids_to_zero = [1]
            runner.execute_model(step)
            self.assertEqual(calls, [("wait", None), "update", "forward"])

            runner._pd_source_reuse = True
            runner.kv_cache_config = NS(num_blocks=8)
            connector.prepare_pd_cache_update = lambda ids: calls.append(("cache", ids))
            context.cudagraph_runtime_mode.name = "NONE"
            step.kv_cache_block_copies = [NS(src_block_id=2, dst_block_id=3)]
            calls.clear()
            runner.execute_model(step)
            self.assertEqual(calls, [("cache", {1, 3}), "update", ("wait", blocks), "forward"])
            for field, value in (("new_block_ids_to_zero", [8]), ("preempted_req_ids", {"r"})):
                calls.clear()
                with patch.object(step, field, value):
                    runner.execute_model(step)
                self.assertEqual(calls, [("wait", None), "update", "forward"])

            calls.clear()
            step.new_block_ids_to_zero = step.kv_cache_block_copies = None
            step.total_num_scheduled_tokens = 0
            with patch.object(NativeRunnerBoundary, "execute_model", lambda *_: calls.append("empty")):
                runner.execute_model(step)
            self.assertEqual(calls, [("cache", set()), "empty"])
            self.assertIsNone(runner._pd_prefill_step)

    def test_idle_prefill_skips_only_proven_write_free_dummy_runs_after_dp_vote(self):
        runner = self.runner_type.__new__(self.runner_type)
        runner._pd_check_prefill_writes = runner._pd_allow_idle_dummy = True
        calls = []
        connector = NS(
            wait_for_pd_sources=lambda: calls.append("wait"),
            prepare_pd_cache_update=lambda ids: calls.append(("reap", ids)),
        )
        mode = NS(name="NONE")

        def dummy(runner, *args, **kwargs):
            calls.append("vote")
            runner._should_build_dummy_attn_metadata(False, False, mode)
            calls.append("forward")

        with (
            patch.object(self.runner_module, "has_kv_transfer_group", return_value=True),
            patch.object(self.runner_module, "get_kv_transfer_group", return_value=connector),
            patch.object(NativeRunnerBoundary, "_dummy_run", dummy, create=True),
            patch.object(
                NativeRunnerBoundary, "_should_build_dummy_attn_metadata", return_value=False, create=True
            ) as build,
        ):
            flags = dict(count_kvaf_round=True, skip_gdn_state_update=True, uniform_decode=True)
            runner._dummy_run(2, **flags)
            self.assertEqual(calls, ["vote", ("reap", ()), "forward"])
            self.assertFalse(runner._pd_idle_dummy)
            calls.clear()
            mode.name = "FULL"
            build.return_value = True
            runner._dummy_run(2, **flags)
            self.assertEqual(calls, ["vote", "wait", "forward"])
            runner._pd_allow_idle_graph = True
            calls.clear()
            runner._dummy_run(2, **flags)
            self.assertEqual(calls, ["vote", ("reap", ()), "forward"])
            for extra in ({"force_attention": True}, {"is_profile": True}, {"is_graph_capturing": True}, {}):
                calls.clear()
                runner._dummy_run(2, **(flags if extra else {}), **extra)
                self.assertEqual(calls, ["wait", "vote", "forward"])
            calls.clear()
            mode.name = "PIECEWISE"
            runner._dummy_run(2, **flags)
            self.assertEqual(calls, ["vote", "wait", "forward"])

    def test_native_skip_marker_precedes_dummy_forward(self):
        runner = self.runner_type.__new__(self.runner_type)
        runner.is_kv_producer = True
        runner.effective_drafter_max_model_len = 4096
        trace = []
        connector = NS(skip_pd_drafting=lambda limit: trace.append(("skip", limit)))
        runner_module = self.runner_module
        with (
            patch.object(runner_module, "get_kv_transfer_group", return_value=connector),
            patch.object(
                NativeRunnerBoundary,
                "_skip_drafting",
                side_effect=lambda *args, **kwargs: trace.append("dummy") or 7,
                create=True,
            ),
        ):
            self.assertEqual(runner._skip_drafting("scheduler"), 7)
        self.assertEqual(trace, [("skip", 4096), "dummy"])

    def test_successful_native_graph_proposal_proves_mtp_write(self):
        runner = self.runner_type.__new__(self.runner_type)
        runner.is_kv_producer = True
        connector = Mock()
        runner_module = self.runner_module
        result = object()
        with (
            patch.object(runner_module, "get_kv_transfer_group", return_value=connector),
            patch.object(NativeRunnerBoundary, "propose_draft_token_ids", return_value=result, create=True),
        ):
            self.assertIs(runner.propose_draft_token_ids("sample"), result)
        connector.complete_pd_drafting.assert_called_once_with()

    def test_early_event_callback_runs_after_native_forward_before_logits(self):
        # Execute the real proposer method with CPU tensors and a callable
        # model, so the test does not depend on torch module forward hooks.
        path = ROOT / "vllm_ascend/spec_decode/llm_base_proposer.py"
        tree = ast.parse(path.read_text())
        proposer_class = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendSpecDecodeBaseProposer"
        )
        method = next(
            node
            for node in proposer_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "_run_merged_draft"
        )
        namespace = {
            "torch": torch,
            "SamplingMetadata": object,
            "_split_draft_outputs": lambda output: (output, output),
            "lmhead_tp_enable": lambda: False,
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)

        trace = []
        states = torch.zeros(1, 2)

        class DraftModel:
            def __call__(self, **kwargs):
                trace.append("model")
                return states

            def compute_logits(self, hidden_states):
                trace.append("logits")
                return hidden_states

        runner = self.runner_type.__new__(self.runner_type)
        runner.is_kv_producer = runner._pd_check_prefill_writes = True
        runner._pd_draft_source_gid = 3
        runner.drafter = NS(
            before_draft_forward_callback=None,
            draft_forward_callback=None,
            runner=None,
            model=DraftModel(),
            method="mtp",
            input_ids=torch.tensor([0]),
            _get_positions=torch.arange,
            pass_hidden_states_to_model=False,
            _share_mtp_indices=False,
            _sample_draft_from_logits=lambda logits, _: (logits.argmax(dim=-1), None),
            num_speculative_tokens=1,
        )
        value = config(producer=True)
        connector = CONNECTOR.PDKVoffloadConnector(value, Role.WORKER)
        connector.worker = NS(
            bind=lambda _: None,
            wait_draft=lambda _: trace.append("wait"),
            begin_draft_forward=lambda: trace.append("begin") or True,
            record_draft_forward=lambda: trace.append("record"),
            complete_drafting=lambda: trace.append("complete"),
        )
        self.assertFalse(connector.begin_pd_draft_forward())
        connector.bind_connector_metadata(NS())

        def propose(runner):
            return namespace["_run_merged_draft"](runner.drafter, 1, 1, torch.tensor([0]), None, None, [], 1)

        with (
            patch.object(self.runner_module, "get_kv_transfer_group", return_value=connector),
            patch.object(NativeRunnerBoundary, "propose_draft_token_ids", propose, create=True),
        ):
            self.assertEqual(runner.propose_draft_token_ids().tolist(), [[0]])
        self.assertEqual(trace, ["wait", "begin", "model", "record", "logits", "complete"])
        self.assertIsNone(runner.drafter.draft_forward_callback)

    def test_failed_native_proposal_cannot_prove_mtp_write(self):
        runner = self.runner_type.__new__(self.runner_type)
        runner.is_kv_producer = True
        runner._pd_check_prefill_writes = True
        runner._pd_draft_source_gid = 3
        runner.drafter = NS(draft_forward_callback=None)
        connector = Mock()
        connector.begin_pd_draft_forward.return_value = True
        runner_module = self.runner_module
        with (
            patch.object(runner_module, "get_kv_transfer_group", return_value=connector),
            patch.object(
                NativeRunnerBoundary,
                "propose_draft_token_ids",
                side_effect=RuntimeError("native proposal failed"),
                create=True,
            ),
            self.assertRaisesRegex(RuntimeError, "native proposal failed"),
        ):
            runner.propose_draft_token_ids("sample")
        connector.complete_pd_drafting.assert_not_called()
        self.assertIsNone(runner.drafter.draft_forward_callback)
        self.assertEqual(
            [call[0] for call in connector.mock_calls],
            ["wait_for_pd_draft_sources", "begin_pd_draft_forward", "abort_pd_draft_forward"],
        )

    def test_draft_write_proof_requires_same_step_mapping_and_unpadded_forward(self):
        runner, _ = self.runner(decode=False)
        runner.is_kv_producer = runner._pd_check_prefill_writes = True
        runner.kvaf_adapter = None
        runner.drafter.num_speculative_tokens = 1
        runner.drafter.before_draft_forward_callback = None
        runner._pd_draft_source_gid = 3
        runner._pd_draft_plane_groups = frozenset((3, 4))
        slots = torch.arange(128, dtype=torch.int64)
        runner.input_batch = NS(req_ids=["r"], block_table=[None] * 3 + [NS(slot_mapping=NS(gpu=slots))])
        runner._pd_prefill_write_blocks = Mock(return_value={3: {5}})
        connector = Mock()
        frame = object()

        def propose(runner):
            callback = runner.drafter.before_draft_forward_callback
            if callback is not None:
                callback(num_input_tokens, 128)

        def sample(runner):
            runner.propose_draft_token_ids()

        with (
            patch.object(self.runner_module, "get_kv_transfer_group", return_value=connector),
            patch.object(NativeRunnerBoundary, "propose_draft_token_ids", propose, create=True),
            patch.object(NativeRunnerBoundary, "sample_tokens", sample, create=True),
        ):
            for case in ("eligible", "padded", "remapped_slots", "new_frame", "spec_decode", "new_step"):
                with self.subTest(case=case):
                    connector.reset_mock()
                    connector.pd_bound_frame.return_value = frame
                    runner._pd_prefill_step = object()
                    runner._save_pd_draft_write_proof(connector, 128)
                    runner.execute_model_state = NS(
                        scheduler_output=object() if case == "new_step" else runner._pd_prefill_step,
                        spec_decode_metadata=object() if case == "spec_decode" else None,
                        spec_decode_common_attn_metadata=NS(
                            slot_mapping=slots.clone() if case == "remapped_slots" else slots[:128],
                            num_actual_tokens=128,
                            num_reqs=1,
                        ),
                    )
                    if case == "new_frame":
                        connector.pd_bound_frame.return_value = object()
                    num_input_tokens = 129 if case == "padded" else 128
                    runner.sample_tokens()
                    connector.wait_for_pd_draft_sources.assert_called_once()
                    arguments = connector.wait_for_pd_draft_sources.call_args.args
                    self.assertEqual(
                        arguments[0] if arguments else None, {3: {5}, 4: {5}} if case == "eligible" else None
                    )
                    self.assertIsNone(runner._pd_draft_write_proof)
                    self.assertIsNone(runner.drafter.before_draft_forward_callback)


if __name__ == "__main__":
    unittest.main()
