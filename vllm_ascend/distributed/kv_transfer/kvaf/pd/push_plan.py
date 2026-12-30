# SPDX-License-Identifier: Apache-2.0
"""Request-level HBM WRITE planning. D grants pages, P expands offsets."""

from .layout import BLOCK_SIZE, LayerLayout, LayerPlan, Plane, Segments, coalesce_push, contributor_range, plan_layer
from .push import SOURCE_PUSH_V1


def bind_push_layouts(group, layouts):
    """Bind the negotiated geometry in the same layer order as the target ticket."""
    for (name, registration), (layer, geometry) in zip(group.layers.items(), layouts, strict=True):
        if layer != name:
            raise ValueError("HBM WRITE target MR order differs from source registration")
        nbytes, planes = geometry
        if any(type(start) is not int or start < 0 for _, start, _, _ in planes):
            raise ValueError("invalid HBM WRITE plane offset")
        # Use a non-null coordinate origin solely for LayerLayout's range
        # checks. It cancels in every offset. Only the SDK owns remote bases.
        origin = 1
        target = LayerLayout(
            name,
            origin,
            nbytes,
            tuple(Plane(key, origin + start, blocks, width) for key, start, blocks, width in planes),
        )
        if {p.name for p in registration.layout.planes} != {p.name for p in target.planes}:
            raise ValueError("P/D disagree about the indexer owner")
        registration.push_layout = target
        registration.push_geometry = registration.layout.relative_layout(), target.relative_layout()


def plan_receive_pages(request, message, source, memory, slot, replay_tail):
    """Keep the original main-KV READ cursor on D and grant one logical WRITE per layer."""
    tokens, member = message["tokens"], message["member"]
    full, tail = divmod(tokens, BLOCK_SIZE)
    pages = full + bool(tail)
    target = memory.offload_main
    resident = target and "resident_pages" in request
    blocks = tuple(range(full)) if target and member == 0 and not resident else ()
    main = source.offsets("main", message["tables"]["main"], blocks) if blocks else ()
    replay = bool(replay_tail and not tail and blocks)
    plan = LayerPlan(blocks, main, Segments(), replay)

    owns_main = member == 0 and not resident and (tail or replay or (not target and full))
    owns_index = "indexer" in memory.groups and contributor_range(pages, member, message["ratio"])
    if not (owns_main or owns_index):
        return plan, ()

    # Keep the original tuple identities for pickle memoization across
    # layers. A Target's virtual main IDs never describe writable HBM.
    tables = memory.tables(request["seed"].blocks)
    if target:
        tables["main"] = None if resident else slot
    return plan, ((tables, replay),)


def expand_push_pages(sender, endpoint, entries):
    """Validate all templates before any WRITE or CPU Ready can be issued."""
    templates = {}
    resident_request = any("resident_pages" in reply for _, reply in entries.values())
    tail_slot = None
    for layer, (message, reply) in entries.items():
        if reply["job"] != message["job"]:
            raise ValueError("HBM WRITE grant does not match the requested job")
        resident_write = int("resident_pages" in reply)
        pages = reply[SOURCE_PUSH_V1]
        if len(pages) + resident_write != reply["count"]["npu"] or len(pages) > 1:
            raise ValueError("incomplete HBM WRITE page grant")
        if not pages:
            reply["push"] = ()
            continue
        registration = sender.registrations[endpoint, layer]
        target = sender.memories[layer].offload_main
        # D reuses the same immutable grant for equal templates. Scope the
        # cache to this one request, contributor and target worker.
        key = (
            registration.push_geometry,
            target,
            tuple((k, id(v)) for k, v in message["tables"].items()),
            id(pages),
        )
        if key not in templates:
            tables, replay = pages[0]
            resident = target and tables["main"] is None
            if type(replay) is not bool or (resident and sender._resident_writers is None):
                raise ValueError("invalid HBM WRITE replay or residency grant")
            if target:
                slot = tables["main"]
                if message["member"] == 0 and resident != resident_request:
                    raise ValueError("inconsistent HBM WRITE residency across Target layers")
                if not resident:
                    if type(slot) is not int or (tail_slot is not None and slot != tail_slot):
                        raise ValueError("inconsistent HBM WRITE tail slot across Target layers")
                    tail_slot = slot
                # The tail always occupies a single physical slot. The
                # resident pool uses a separate binding and ownership proof.
                tables = dict(tables, main=(tables["main"],) * (message["tokens"] // BLOCK_SIZE + 1))
            plan = plan_layer(
                registration.layout,
                registration.push_layout,
                message["tables"],
                tables,
                message["tokens"],
                member=message["member"],
                ratio=message["ratio"],
                bulk_offsets=True,
                offload_main=target,
                resident_main=resident,
                replay_tail=replay,
                hbm_only=True,
            )
            spans = coalesce_push(plan.hbm)
            if not spans.lengths or plan.replay_tail != replay:
                raise ValueError("invalid HBM WRITE page grant")
            # One completion proof covers all SDK chunks. write_batches
            # enforces both the byte limit and the segment cap after merging.
            templates[key] = ((spans.sources, spans.destinations, spans.lengths),)
        reply["push"] = templates[key]
