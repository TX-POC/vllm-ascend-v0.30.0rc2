# SPDX-License-Identifier: Apache-2.0
"""Grouped CPU Pull uses real contiguous storage, independent of the NPU WRITE views."""

import importlib
import unittest
from dataclasses import replace
from functools import partial
from unittest.mock import Mock

import test_kvaf_pd_flow as flow
import torch

registration = importlib.import_module(f"{flow.PACKAGE}.pd.registration")
memory = flow.MEMORY


def aligned(size):
    alignment = memory.CACHE_ALIGNMENT
    storage = torch.empty(size + alignment, dtype=torch.int8)
    return storage.narrow(0, -storage.data_ptr() % alignment, size)


def layers(count, width):
    # Spec insertion order is deliberately different from layer order.
    targets = {
        f"model.layers.{i}.attn": {"main": 0, "indexer": 1, "scale": 1} if i % 2 else {"main": 0}
        for i in reversed(range(count))
    }
    slab = memory.PrefillSlab(targets, 2, aligned, cpu_pull_batch_layers=width)
    result = {}
    for name, groups in targets.items():
        view = memory.allocate_layer(
            2,
            2 if "indexer" in groups else 0,
            device="cpu",
            groups=groups,
            offload_main=True,
            allocator=partial(slab.view, name),
        )
        view.cpu_tensor = slab.cpu_view(name)
        result[name] = view
    return registration.pull_groups(result, cross_layer_pull=True, cpu_pull_batch_layers=width)


class TestPullRegistration(unittest.TestCase):
    def peer(self, group, width):
        self.sdk = flow.SDK()
        return registration.PeerRegistration(
            self.sdk,
            "D",
            group,
            dict(version=2, region_id=3, epoch=1),
            device_id=0,
            cpu_eid="",
            npu_eid="",
            push=True,
            cpu_pull_batch_layers=width,
        )

    def test_numeric_order_interleaved_lanes_and_short_last_group(self):
        for width in (2, 4):
            groups = layers(13, width)
            for lane, key in enumerate(("target", "target-1")):
                names = [f"model.layers.{i}.attn" for i in range(13) if i // width % 2 == lane]
                self.assertEqual(list(groups[key]), names)
                peer = self.peer(groups[key], width)
                peer.register(None, "stream")
                self.assertEqual(len(peer.cpu.tensors), (len(names) + width - 1) // width)
                for i, name in enumerate(names):
                    view = peer.layers[name]
                    entry = view.metadata
                    self.assertIs(view.tensor, groups[key][name].tensor)
                    self.assertEqual(entry.mr_id, i + 1)
                    self.assertEqual(entry.cpu_mr_id, i // width + 1)
                    mr = peer.cpu.tensors[entry.cpu_mr_id - 1]
                    self.assertEqual(entry.cpu_mr_offset, i % width * memory.CACHE_ALIGNMENT)
                    self.assertEqual(mr.data_ptr() + entry.cpu_mr_offset, view.tensor.data_ptr())
                    self.assertEqual(entry.cpu_mr_length, mr.numel())
                    main = groups[key][name].planes["main"][1]
                    main.fill_(i + 1)
                    offset = entry.cpu_mr_offset + entry.layout.offset("main", (1,), 0)
                    self.assertTrue(torch.equal(mr[offset : offset + 128 * 656], main.view(-1)))
                    ready = view.ready("cpu", Mock())
                    self.assertEqual(ready.mr_id, entry.cpu_mr_id)
                    self.sdk.acknowledged.add((ready.source.source_id, ready.sequence))
                    view.release("cpu", ready)
                peer.close()

    def test_shared_mr_release_requires_original_layer_and_epoch(self):
        peer = self.peer(layers(2, 2)["target"], 2)
        peer.register(None, "stream")
        first, second = peer.layers.values()
        token = second.ready("cpu", Mock())
        with self.assertRaises(ValueError):
            first.release("cpu", token)
        with self.assertRaises(ValueError):
            replace(second.metadata, region_epoch=2).check_ready("cpu", token)
        with self.assertRaises(ValueError):
            replace(second.metadata, cpu_mr_length=token.source.mr_length + 1).check_ready("cpu", token)
        with self.assertRaises(RuntimeError):
            first.ready("cpu", Mock())
        with self.assertRaises(RuntimeError):
            peer.close()
        self.sdk.acknowledged.add((token.source.source_id, token.sequence))
        second.release("cpu", token)
        peer.close()

    def test_reject_cross_slab_short_or_overlapping_mr(self):
        group = layers(2, 2)["target"]
        first, second = (view.metadata for view in self.peer(group, 2).layers.values())
        for bad in (
            replace(second, group="other"),
            replace(second, cpu_mr_id=2),
            replace(second, cpu_mr_offset=0),
            replace(second, cpu_mr_length=first.layout.nbytes),
            replace(second, layout=replace(first.layout, name=second.layout.name)),
        ):
            with self.assertRaises(ValueError):
                registration.validate_cpu_mr_group([first, bad], 2)
        with self.assertRaises(ValueError):
            registration.validate_cpu_mr_group([first], 2)
        for layer in group.values():
            layer.cpu_tensor = layer.tensor
        with self.assertRaises(ValueError):
            self.peer(group, 2)
        group = layers(2, 2)["target"]
        group[next(iter(group))].cpu_tensor = torch.empty(128, dtype=torch.int8)
        with self.assertRaises(ValueError):
            self.peer(group, 2)
