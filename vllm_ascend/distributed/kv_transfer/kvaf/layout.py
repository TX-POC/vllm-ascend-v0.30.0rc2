# SPDX-License-Identifier: Apache-2.0
"""Describe bound cache views without importing torch or changing allocations."""

from collections import Counter
from dataclasses import dataclass, replace
from math import prod
from typing import Any

RuntimeKey = tuple[int, int] | tuple[int, int, str]


@dataclass(frozen=True)
class KVCachePlane:
    """One tensor view; page_bytes is payload, page_stride_bytes includes gaps.

    direct_token_read means one token is contiguous within this plane. It does
    not mean separate planes (such as indexer K and scale) can be read together.
    """

    shape: tuple[int, ...]
    dtype: str
    stride: tuple[int, ...]
    device: str
    data_ptr: int
    page_bytes: int
    page_stride_bytes: int
    token_bytes: int | None
    direct_token_read: bool


@dataclass(frozen=True)
class KVCacheLayout:
    """One physical cache with all layer aliases; page_bytes comes from its spec."""

    layer_names: tuple[str, ...]
    group_ids: tuple[int, ...]
    roles: tuple[str, ...]
    cache_kind: str  # "main" or "indexer", independently of draft ownership.
    block_size: int
    page_bytes: int
    packed_c8: bool
    planes: tuple[KVCachePlane, ...]


def _describe_plane(tensor: Any, block_size: int) -> KVCachePlane:
    shape = tuple(int(size) for size in tensor.shape)
    stride = tuple(int(size) for size in tensor.stride())
    if len(shape) < 2 or any(size <= 0 for size in shape):
        raise ValueError(f"KVAF requires nonempty block-first cache views, got {shape}")
    item_bytes = int(tensor.element_size())
    page_bytes = prod(shape[1:]) * item_bytes
    # Current SFA caches use (blocks, tokens, heads, features). Other tensor
    # layouts remain described, but are not advertised as directly readable.
    direct = len(shape) >= 3 and shape[1] == block_size
    expected_stride = 1
    for size, actual_stride in reversed(tuple(zip(shape[2:], stride[2:]))):
        direct = direct and (size == 1 or actual_stride == expected_stride)
        expected_stride *= size
    token_bytes = page_bytes // block_size if direct else None
    direct = direct and stride[1] == expected_stride and stride[0] >= block_size * stride[1]
    return KVCachePlane(
        shape,
        str(tensor.dtype),
        stride,
        str(tensor.device),
        int(tensor.data_ptr()),
        page_bytes,
        stride[0] * item_bytes,
        token_bytes if direct else None,
        direct,
    )


def describe_cache_layouts(
    kv_caches: dict[str, Any],
    kv_cache_config: Any,
    draft_layer_names: tuple[str, ...] = (),
    *,
    layer_specs: dict[str, Any] | None = None,
    separate_targets: bool = False,
) -> tuple[KVCacheLayout, ...]:
    """Describe actual bound tensors and deduplicate identical shared views.

    Pass the runner's resolved layer_specs to retain live indexer overrides.
    Uniform groups retain per-layer specs. Draft names must come from the
    runner's actual draft ownership; layer-name substrings are not sufficient.
    Distinct views of one backing allocation remain distinct planes/layouts.
    With separate_targets, layers sharing a compute buffer retain distinct
    scheduler block tables and DDR ownership.
    No tensors are retained and no device data is read.
    """
    specs = {}
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        group_spec = group.kv_cache_spec
        group_layer_specs = getattr(group_spec, "kv_cache_specs", {})
        for name in group.layer_names:
            spec = (layer_specs or {}).get(name, group_layer_specs.get(name, group_spec))
            specs[name] = (group_id, spec)
    drafts = frozenset(draft_layer_names)
    layouts: dict[tuple, KVCacheLayout] = {}
    for name, cache in kv_caches.items():
        if name not in specs:
            raise ValueError(f"No KV cache spec for layer {name}")
        group_id, spec = specs[name]
        block_size, page_bytes = int(spec.block_size), int(spec.page_size_bytes)
        if block_size <= 0 or page_bytes <= 0:
            raise ValueError(f"Invalid KV cache spec for layer {name}")
        tensors = cache if isinstance(cache, (tuple, list)) else (cache,)
        if not tensors:
            raise ValueError(f"No cache planes for layer {name}")
        planes = tuple(_describe_plane(tensor, block_size) for tensor in tensors)
        identity = tuple((plane.device, plane.data_ptr, plane.shape, plane.stride, plane.dtype) for plane in planes)
        is_indexer = hasattr(spec, "sfa_dcp_replicated_indexer_size")
        cache_kind = "indexer" if is_indexer else "main"
        role = "draft" if name in drafts else "indexer" if is_indexer else "target"
        if separate_targets and role == "target":
            identity = (name,)
        packed_c8 = bool(getattr(spec, "cache_sparse_sfa_c8", False))
        previous = layouts.get(identity)
        if previous is None:
            layouts[identity] = KVCacheLayout(
                (name,), (group_id,), (role,), cache_kind, block_size, page_bytes, packed_c8, planes
            )
        else:
            if (previous.block_size, previous.page_bytes, previous.packed_c8, previous.cache_kind) != (
                block_size,
                page_bytes,
                packed_c8,
                cache_kind,
            ):
                raise ValueError(f"Shared KV cache has incompatible specs: {previous.layer_names}, {name}")
            layouts[identity] = replace(
                previous,
                layer_names=(*previous.layer_names, name),
                group_ids=tuple(sorted(set((*previous.group_ids, group_id)))),
                roles=tuple(sorted(set((*previous.roles, role)))),
            )
    return tuple(layouts.values())


TOPK = 2048
MAX_QUERIES = 4
BLOCK_SIZE = 128
FUSED_HISTORY_ALIGNMENT = BLOCK_SIZE  # LIFetchV2 score tile.
FUSED_MAX_HISTORY = 1 << 20
NATIVE_SOURCE_CAPACITY = (1 << 20) + 20 * BLOCK_SIZE
NATIVE_SLOT_CAPACITY = (1 << 17) + 20 * 128
NATIVE_BITMAP_WORDS = 4176

GROUP_WIDTH = 4


def fused_history_capacity(max_model_len: int) -> int:
    """Size V2 score history to the scheduler-visible model context."""
    if not 0 < max_model_len <= FUSED_MAX_HISTORY:
        raise ValueError(f"LIFetch V2 max_model_len must be between 1 and {FUSED_MAX_HISTORY}")
    return (max_model_len + FUSED_HISTORY_ALIGNMENT - 1) // FUSED_HISTORY_ALIGNMENT * FUSED_HISTORY_ALIGNMENT


def index_groups(names, forward_context, group_size=GROUP_WIDTH):
    """Choose the physical KV layout without changing logical TopK sharing."""
    return _index_groups(names, lambda name: forward_context[name].impl.skip_topk, group_size)


def target_index_groups(hf_text_config):
    """Reconstruct Target groups on a PP=1 scheduler without loaded layer implementations."""
    from vllm_ascend.utils import should_reuse_topk

    return _index_groups(
        range(hf_text_config.num_hidden_layers), lambda layer: should_reuse_topk(hf_text_config, layer), GROUP_WIDTH
    )


def _index_groups(names, skip_topk, group_size):
    if type(group_size) is not int or group_size not in (1, GROUP_WIDTH):
        raise ValueError("KVAF physical group size must be 1 or 4")
    if group_size == 1:
        return tuple((name,) for name in names)
    runs = []
    for name in names:
        if not runs or not skip_topk(name):
            runs.append([])
        runs[-1].append(name)
    groups = []
    for run in runs:
        for start in range(0, len(run), group_size):
            chunk = run[start : start + group_size]
            groups.extend([tuple(chunk)] if len(chunk) == group_size else [(name,) for name in chunk])
    return tuple(groups)


def bind_decode_index_groups(indexed_impls, group_size):
    """Bind backbone layers before capture, reusing the model's TopK buffers.

    Preserve full layers before the checkpoint's first shared-index run. For
    example, FFSSSFSSS keeps layer 0 independent and groups [1..4], [5..8].
    A final partial group is allowed. MTP draft layers must be excluded by the
    caller; their existing sharing rules are independent of backbone grouping.
    """
    if group_size == 1:
        return
    if type(group_size) is not int or group_size != 4:
        raise ValueError("KVAF decode index share group size must be 1 or 4")
    layers = sorted(indexed_impls, key=lambda item: item[0])
    if not layers or [layer_id for layer_id, _ in layers] != list(range(len(layers))):
        raise ValueError("KVAF decode index sharing requires contiguous, distinct backbone layers starting at 0")
    first_shared = next((layer_id for layer_id, impl in layers if impl.skip_topk), None)
    group_start = first_shared - 1 if first_shared is not None else 0
    owner = None
    bindings = []
    for layer_id, impl in layers:
        if layer_id < group_start or (layer_id - group_start) % group_size == 0:
            owner = impl
            if not owner.runtime_has_indexer or owner.skip_topk:
                raise ValueError(f"KVAF decode index group must start with a computing Indexer: layer {layer_id}")
            buffer = owner.topk_indices_buffer
            if (
                buffer is None
                or buffer.ndim not in (2, 3)
                or (buffer.ndim == 3 and buffer.shape[1] != 1)
                or buffer.shape[-1] != TOPK
            ):
                raise ValueError(f"KVAF decode index owner needs a model TopK buffer of width {TOPK}: layer {layer_id}")
        if owner is None:
            raise ValueError("KVAF decode index sharing starts inside a group without its owner")
        if impl.runtime_has_indexer and impl.indexer.topk_tokens != TOPK:
            raise ValueError("KVAF decode index sharing requires the same TopK width in every group member")
        bindings.append((impl, owner))
    # Validate the entire topology before mutating any attention implementation.
    for impl, owner in bindings:
        impl.kvaf_index_owner = owner


def profile_target_layouts(cache_state, specs) -> tuple[KVCacheLayout, ...]:
    """Describe DDR geometry before scheduler groups and final HBM addresses exist."""
    layouts = []
    for names, tensor in zip(cache_state.groups, cache_state.policy.hot, strict=True):
        # A deferred pool replaces these views after the HBM split. Never
        # retain a temporary address or use it for an output registration.
        plane = replace(_describe_plane(tensor, BLOCK_SIZE), data_ptr=0)
        for name in names:
            spec = specs[name]
            if spec.block_size != BLOCK_SIZE or spec.page_size_bytes != plane.page_bytes:
                raise ValueError(f"{name}: KVAF Target spec differs from the profile buffer geometry")
            layouts.append(
                KVCacheLayout(
                    (name,),
                    (),
                    ("target",),
                    "main",
                    BLOCK_SIZE,
                    plane.page_bytes,
                    bool(getattr(spec, "cache_sparse_sfa_c8", False)),
                    (plane,),
                )
            )
    return tuple(layouts)


def grouped_layouts(layouts, groups):
    targets = {name: layout for layout in layouts for name in layout.layer_names}
    result = []
    for names in groups:
        first = targets[names[0]]
        width = len(names)
        for name in names:
            other = targets[name]
            if (other.block_size, other.group_ids, other.planes[0].token_bytes) != (
                first.block_size,
                first.group_ids,
                first.planes[0].token_bytes,
            ):
                raise ValueError("Grouped KV layers require identical token geometry and scheduler block tables")
        plane = first.planes[0]
        packed = replace(
            plane,
            token_bytes=plane.token_bytes * width,
            page_bytes=plane.page_bytes * width,
            page_stride_bytes=plane.page_bytes * width,
        )
        result.append(replace(first, layer_names=names, page_bytes=first.page_bytes * width, planes=(packed,)))
    return tuple(result)


def runtime_weights(target_layouts, slot_alignment=4096, runtime_keys=None):
    """Physical DDR demand for Target KV pages, including slot alignment."""
    weights = Counter()
    runtime_keys = runtime_keys or {}
    for layout in target_layouts:
        geometry = (layout.planes[0].token_bytes, layout.block_size)
        weights[runtime_keys.get(layout.layer_names, geometry)] += layout.page_bytes / layout.block_size
    for geometry in weights:
        payload = geometry[0] * geometry[1]
        allocated = (payload + slot_alignment - 1) // slot_alignment * slot_alignment
        weights[geometry] *= allocated / payload
    return weights


HISTORY = MAX_QUERIES * TOPK
TAIL = 3 * BLOCK_SIZE
SLOTS = HISTORY + TAIL
TOKEN_BYTES = 656
