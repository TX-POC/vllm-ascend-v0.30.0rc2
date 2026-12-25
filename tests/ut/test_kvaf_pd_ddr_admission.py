# SPDX-License-Identifier: Apache-2.0
"""D-side admission before allocating native blocks or advertising a receive."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import test_kvaf_pd_integration as integration

LAYERS = 78
SLOT_BYTES = 84 * 1024
GIB = 1 << 30


class TestPDAdmission(unittest.TestCase):
    def scheduler(self, *, pages=None, threshold=0, maximum=1 << 20, **options):
        config = integration.config()
        config.model_config.hf_text_config = NS(num_hidden_layers=LAYERS)
        config.model_config.max_model_len = maximum
        config.scheduler_config.max_num_seqs = 8
        config.kv_transfer_config.kv_connector_extra_config.update(options)
        config.additional_config["kvaf_config"].update(
            ddr_size_gb=256 if pages is None else pages * SLOT_BYTES * LAYERS / GIB,
            hbm_group_size=4,
            resident_threshold=threshold,
            logical_history_to_target_ratio=5 if threshold else 0,
        )
        cache = NS(
            num_blocks=1 + 4 * 5 * 1024,
            kv_cache_groups=[
                NS(kv_cache_spec=NS(block_size=128), layer_names=[name])
                for name in ("main", "indexer", "mtp", "mtp_indexer")
            ],
        )
        consumer = integration.SCHEDULER.ConsumerScheduler(config, True, cache)
        self.addCleanup(consumer.shutdown)
        return consumer

    @staticmethod
    def request(name, prompt, output=1):
        req = integration.TestNativeSchedulers.request(name)
        req.prompt_token_ids = range(prompt)
        req.num_prompt_tokens = prompt
        req.max_tokens = output
        return req

    @staticmethod
    def allocate(consumer, request):
        blocks = range(1, (request.num_prompt_tokens + 127) // 128 + 1)
        with patch.object(integration.NATIVE.SFAPDRD2HScheduler, "_submit_metaserver_request"):
            consumer.update_state_after_alloc(
                request, NS(get_block_ids=lambda: (blocks,) * 4), request.num_prompt_tokens
            )

    def test_long_requests_share_actual_per_worker_capacity(self):
        consumer = self.scheduler()
        self.assertEqual(consumer._ddr.capacity, 256 * GIB // SLOT_BYTES // LAYERS)
        prompt = (1 << 20) - 1024
        for i in range(5):
            req = self.request(str(i), prompt, 1024)
            self.assertEqual(consumer.get_num_new_matched_tokens(req, 0), (prompt, True))
            self.allocate(consumer, req)
        self.assertEqual(consumer._ddr.used, 5 * 8192)
        waiting = self.request("wait", prompt, 1024)
        self.assertEqual(consumer.get_num_new_matched_tokens(waiting, 0), (None, False))
        self.assertNotIn("wait", consumer.build_connector_meta(None).requests)
        self.assertEqual(consumer.get_num_new_matched_tokens(self.request("short", 128), 0), (128, True))
        consumer.update_connector_output(NS(finished_recving={req.request_id}))
        self.assertEqual(consumer.get_num_new_matched_tokens(waiting, 0), (None, False))
        self.assertEqual(consumer.request_finished_all_groups(req, ()), (False, None))
        self.assertEqual(consumer.get_num_new_matched_tokens(waiting, 0), (prompt, True))

    def test_probe_preemption_and_deferred_cancellation_are_idempotent(self):
        consumer = self.scheduler(pages=2)
        req = self.request("active", 129)
        for _ in range(2):
            self.assertEqual(consumer.get_num_new_matched_tokens(req, 0), (129, True))
        self.assertEqual(consumer._ddr.used, 0)
        self.allocate(consumer, req)
        # A local recovery Put may reserve the entire rounded-up prompt.
        self.assertEqual(consumer._ddr.used, 2)
        self.assertEqual(consumer.get_num_new_matched_tokens(req, 0), (0, False))
        self.allocate(consumer, req)
        self.assertEqual(consumer._ddr.used, 2)
        waiting = self.request("wait", 128)
        self.assertEqual(consumer.request_finished_all_groups(req, ()), (True, None))
        self.assertEqual(consumer.get_num_new_matched_tokens(waiting, 0), (None, False))
        consumer.update_connector_output(NS(finished_recving={"active"}))
        self.allocate(consumer, waiting)
        consumer.update_connector_output(NS(finished_recving={"active"}))
        consumer.request_finished_all_groups(req, ())
        self.assertEqual(consumer._ddr.used, 1)

    def test_resident_direct_push_preset_and_staged_receive(self):
        for direct in (True, False):
            with self.subTest(direct=direct):
                options = {} if direct else {"optimize_resident_direct_push": False}
                consumer = self.scheduler(
                    pages=4, threshold=512, request_level_transfer=True, optimize_cpu_pull_pipeline=True, **options
                )
                self.allocate(consumer, self.request("resident", 257, 255))
                self.assertEqual(consumer._ddr.used, 0 if direct else 2)
                offload = self.request("offload", 257, 256)
                expected = (257, True) if direct else (None, False)
                self.assertEqual(consumer.get_num_new_matched_tokens(offload, 0), expected)

    def test_partial_pages_and_mtp_placeholders_do_not_need_ddr(self):
        consumer = self.scheduler(pages=1, maximum=256)
        self.allocate(consumer, self.request("partial", 125, 1))
        self.assertEqual(consumer._ddr.used, 0)
        self.allocate(consumer, self.request("aligned", 128, 127))
        self.assertEqual(consumer._ddr.used, 1)
        self.assertEqual(consumer.get_num_new_matched_tokens(self.request("tiny", 12), 0), (12, True))

    def test_layered_direct_push_does_not_spend_occupied_ddr(self):
        consumer = self.scheduler(pages=4, threshold=512, optimize_resident_direct_push=True)
        self.allocate(consumer, self.request("offload", 512))
        self.assertEqual(consumer._ddr.used, 4)
        resident = self.request("resident", 511)
        self.assertEqual(consumer.get_num_new_matched_tokens(resident, 0), (511, True))
        self.allocate(consumer, resident)
        self.assertEqual(consumer._ddr.used, 4)

    def test_rejected_native_allocation_does_not_charge_ddr(self):
        consumer = self.scheduler(pages=2)
        req = self.request("invalid", 256)
        with self.assertRaisesRegex(RuntimeError, "all SFA KV cache groups"):
            consumer.update_state_after_alloc(req, NS(get_block_ids=lambda: ([1, 2],)), 256)
        self.assertEqual(consumer._ddr.used, 0)

    def test_horizon_respects_model_limit_and_impossible_request_fails_early(self):
        req = self.request("capped", 128, 4096)
        consumer = self.scheduler(pages=3, maximum=384)
        self.allocate(consumer, req)
        self.assertEqual(consumer._ddr.used, 3)
        small = self.scheduler(pages=2, maximum=384)
        with self.assertRaisesRegex(ValueError, "3 Target DDR pages.*2"):
            small.get_num_new_matched_tokens(self.request("oversized", 128, 4096), 0)
        self.assertFalse(small._pd_requests)

    def test_original_short_context_has_no_per_request_accounting(self):
        self.assertIsNone(self.scheduler(maximum=133120)._ddr)
