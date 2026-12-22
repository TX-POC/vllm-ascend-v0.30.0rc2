# SPDX-License-Identifier: Apache-2.0
"""Plan NUMA-local KVAF service CPU sets and apply them to live services."""

import csv
import os
import sys
from pathlib import Path


def cpu_ids(text):
    cpus = set()
    for item in text.strip().split(","):
        first, _, last = item.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def plan(nodes, cores, allowed, system=Path("/sys/devices/system")):
    """Keep SMT siblings together. Allocate from the top of each node in port order."""
    masks = [set() for _ in nodes]
    for node in sorted(set(nodes)):
        if not node.isdecimal():
            raise ValueError(f"CPU pinning requires a known CPU NUMA node, got {node!r}")
        local = cpu_ids((system / "node" / f"node{node}" / "cpulist").read_text()) & allowed
        indices = [i for i, value in enumerate(nodes) if value == node]
        if not local:
            raise ValueError(f"NUMA {node}: no allowed CPUs")
        if cores is None:
            for i in indices:
                masks[i] = local
            continue
        physical = set()
        for cpu in local:
            siblings = system / "cpu" / f"cpu{cpu}" / "topology/thread_siblings_list"
            physical.add(tuple(sorted(cpu_ids(siblings.read_text()) & local)))
        needed = cores * len(indices)
        if needed > len(physical):
            raise ValueError(f"NUMA {node}: need {needed} physical cores, only {len(physical)} allowed")
        pool = sorted(physical)[-needed:]
        for offset, index in enumerate(indices):
            masks[index] = set().union(*pool[offset * cores : (offset + 1) * cores])
    return masks


def cpu_list(mask):
    if len(mask) > 1 and max(mask) - min(mask) + 1 == len(mask):
        return f"{min(mask)}-{max(mask)}"
    return ",".join(map(str, sorted(mask)))


def apply_live(routes, masks, binary, proc_root=Path("/proc")):
    """Check all service identities before changing any affinity, including background threads."""
    processes = []
    for row in routes:
        proc = proc_root / str(int(row["PID"]))
        args = (proc / "cmdline").read_bytes().split(b"\0")
        port = row["PORT"].encode()
        if (proc / "exe").resolve() != binary or (b"--port", port) not in zip(args, args[1:]):
            raise ValueError(f"PID {row['PID']} is not this checkout's CPU service on port {row['PORT']}")
        processes.append(proc)

    previous = {}
    try:
        for proc, mask in zip(processes, masks):
            # Threads created after their parent is pinned inherit the new mask.
            for task in (proc / "task").iterdir():
                tid = int(task.name)
                old = os.sched_getaffinity(tid)
                if old == mask:
                    continue
                os.sched_setaffinity(tid, mask)
                previous[tid] = (task, old)
            for task in (proc / "task").iterdir():
                if os.sched_getaffinity(int(task.name)) != mask:
                    raise RuntimeError(f"Unexpected CPU affinity for {task}")
    except (OSError, RuntimeError, KeyboardInterrupt):
        for tid, (task, old) in previous.items():
            try:
                if task.exists():
                    os.sched_setaffinity(tid, old)
            except OSError as error:
                print(f"Cannot restore TID {tid}: {error}", file=sys.stderr)
        raise


def main():
    action, count, *args = sys.argv[1:]
    if action == "pin" and count == "numa":
        cores = None
    elif count.isdecimal() and int(count) > 0:
        cores = int(count)
    else:
        raise ValueError("Expected a positive number of physical cores per CPU service")
    if action == "plan":
        for mask in plan(args, cores, os.sched_getaffinity(0)):
            print(cpu_list(mask))
        return
    if action != "pin":
        raise ValueError(f"Unknown action {action}")
    directory, binary = map(Path, args)
    with (directory / "routes.tsv").open() as src:
        routes = sorted(csv.DictReader(src, delimiter="\t"), key=lambda row: int(row["PORT"]))
    if not routes or any(len({row[key] for row in routes}) != len(routes) for key in ("PID", "PORT")):
        raise ValueError("Missing or duplicate CPU services in routes.tsv")
    masks = plan([row["CPU_NODE"] for row in routes], cores, os.sched_getaffinity(0))
    apply_live(routes, masks, binary.resolve())
    for row, mask in zip(routes, masks):
        print(f"Port {row['PORT']} PID {row['PID']} NUMA {row['CPU_NODE']} CPUs={cpu_list(mask)}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"KVAF CPU affinity failed: {exc}")
