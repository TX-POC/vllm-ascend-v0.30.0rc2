#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$script_dir/.." && pwd)"
kvaf_dir="$repo_dir/third_party/KVAF"
binary="$kvaf_dir/build-cpu/runtime/kvaf_cpu_service"
probe="$script_dir/cpu_page_probe.py"
affinity="$script_dir/kvaf_cpu_affinity.py"
mode="${1:-}"
cpu_nodes=(- - - - - - - -)
memory_nodes=(- - - - - - - -)
ub_devices=(udmac1d1e2 udmac1d1e3 udmac1d1e4 udmac1d1e5 udmac0d1e2 udmac0d1e3 udmac0d1e4 udmac0d1e5)

if [[ "$mode" == release-hugetlb ]]; then
  if (( $# != 1 && $# < 3 )); then
    echo "Usage: bash $0 release-hugetlb [1g|32m NUMA_NODE [NUMA_NODE ...]]" >&2
    exit 2
  fi
  shift
  python3 - "$@" <<'PY_RELEASE'
import re
import sys
from pathlib import Path

sizes = {"1g": "hugepages-1048576kB", "32m": "hugepages-32768kB"}
node_root = Path("/sys/devices/system/node")

def check_reservations(pool_name):
    global_pool = Path("/sys/kernel/mm/hugepages") / pool_name
    reserved = int((global_pool / "resv_hugepages").read_text())
    if reserved:
        sys.exit(f"{pool_name}: {reserved} outstanding reservations system-wide; stop their users first")

def idle_count(pool):
    total = int((pool / "nr_hugepages").read_text())
    free = int((pool / "free_hugepages").read_text())
    surplus = int((pool / "surplus_hugepages").read_text())
    if total != free or surplus:
        sys.exit(f"{pool}: pool is not fully idle (total={total}, free={free}, surplus={surplus})")
    return total

pools = []
if len(sys.argv) == 1:
    for node in sorted(node_root.glob("node[0-9]*")):
        if not re.fullmatch(r"node[0-9]+", node.name):
            continue
        for name in sizes.values():
            pool = node / "hugepages" / name
            if pool.is_dir():
                pools.append((node.name[4:], pool))
else:
    size, *nodes = sys.argv[1:]
    if size not in sizes:
        sys.exit("Expected page size 1g or 32m")
    for node in dict.fromkeys(nodes):
        if not re.fullmatch(r"0|[1-9][0-9]*", node):
            sys.exit(f"Invalid NUMA node: {node}")
        pools.append((node, node_root / f"node{node}" / "hugepages" / sizes[size]))

try:
    active = [(node, pool) for node, pool in pools if idle_count(pool)]
    for name in dict.fromkeys(pool.name for _, pool in active):
        check_reservations(name)
    for node, pool in active:
        check_reservations(pool.name)
        before = idle_count(pool)
        target = pool / "nr_hugepages"
        if before:
            target.write_text("0\n")
        after = int(target.read_text())
        print(f"NUMA node {node}: released={before - after} remaining={after} pages ({pool.name})", flush=True)
        if after:
            sys.exit(f"NUMA node {node}: page pool did not shrink to zero")
    if not active:
        print("No reserved HugeTLB pages in the selected pools")
except OSError as exc:
    sys.exit(f"HugeTLB release failed: {exc}")
PY_RELEASE
  exit 0
fi

if [[ "$mode" == stop ]]; then
  log_dir="${2:?Usage: bash $0 stop /tmp/kvaf-pages-base-latest}"
  python3 - "$log_dir" "$binary" <<'PY_STOP'
import os
import signal
import sys
from pathlib import Path

logs = Path(sys.argv[1]).resolve()
binary = Path(sys.argv[2]).resolve()
for filename in ("pids", "monitor.pid"):
    if not (logs / filename).exists():
        continue
    for value in (logs / filename).read_text().split():
        pid = int(value)
        try:
            proc = Path("/proc") / str(pid)
            cmd = (proc / "cmdline").read_bytes().split(b"\0")
            owned = (proc / "exe").resolve() == binary if filename == "pids" else (
                str(logs).encode() in cmd and any(b"cpu_page_probe.py" in part for part in cmd)
            )
            if owned:
                os.kill(pid, signal.SIGTERM)
                print(f"Stopped PID {pid}")
            else:
                print(f"Skipped PID {pid}: no longer this run's process")
        except (FileNotFoundError, ProcessLookupError):
            pass
PY_STOP
  exit 0
fi

if [[ "$mode" == pin ]]; then
  if [[ $# != 3 ]]; then
    echo "Usage: bash $0 pin LOG_DIR CORES_PER_SERVICE|numa" >&2
    exit 2
  fi
  exec python3 "$affinity" pin "$3" "$2" "$binary"
fi

if [[ "$mode" != base && "$mode" != thp ]]; then
  echo "Usage: bash $0 base|thp [--pin-cores N] [LOG_DIR [CPU_NODES MEM_NODES [GATHER_THREADS [GATHER_MODE [HUGETLB_PAGES]]]]]" >&2
  echo "       bash $0 pin LOG_DIR CORES_PER_SERVICE|numa" >&2
  exit 2
fi
pin_cores=""
args=()
while (( $# )); do
  if [[ "$1" == --pin-cores ]]; then
    if [[ -n "$pin_cores" || ! "${2:-}" =~ ^[1-9][0-9]*$ ]]; then
      echo "Expected --pin-cores N once, with N physical cores per CPU service" >&2
      exit 2
    fi
    pin_cores="$2"
    shift 2
  else
    args+=("$1")
    shift
  fi
done
set -- "${args[@]}"
hugetlb_size_kib=""
service_indices=("${!ub_devices[@]}")
route_plan=""
# Named shortcut for automatic NUMA placement with default Gather settings.
if [[ "${3:-}" == --hugetlb-pages ]]; then
  if [[ ( $# != 4 && $# != 6 ) || ( "${4:-}" != auto && ! "${4:-}" =~ ^[1-9][0-9]*$ ) ]]; then
    echo "Usage: bash $0 thp LOG_DIR --hugetlb-pages auto|PAGES_PER_SERVICE [--hugetlb-size 32m]" >&2
    exit 2
  fi
  if [[ $# == 6 ]]; then
    if [[ "$5" != --hugetlb-size || "$6" != 32m ]]; then
      echo "Expected --hugetlb-size 32m, or omit it to use the largest page size" >&2
      exit 2
    fi
    hugetlb_size_kib=32768
  fi
  set -- "$1" "$2" "" "" "" "" "$4"
fi
for command in python3 numactl ss; do
  command -v "$command" >/dev/null
done
test -x "$binary"
test -f "$probe"
if [[ "${7:-}" == auto ]]; then
  route_plan="$(bash "$script_dir/start_vllm_server.sh" --print-kvaf-cpu-plan)"
  service_indices=()
  for port in $(awk '{print $1}' <<< "$route_plan" | sort -nu); do
    service_indices+=("$((port - 28880))")
  done
  [[ "${#service_indices[@]}" -gt 0 ]] || { echo "No local KVAF service routes" >&2; exit 2; }
fi
# Never stop an unrelated service occupying an existing port.
for i in "${service_indices[@]}"; do
  port=$((28880 + i))
  if [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then
    echo "Port $port is occupied. Stop the previous CPU services before starting this run." >&2
    exit 1
  fi
done
# Select from the service's allowed CPUs and memory nodes. Port/device routing
# stays independent of NUMA placement.
if [[ -z "${3:-}${4:-}" ]]; then
  placement="$(python3 - "${service_indices[@]}" -- "${ub_devices[@]}" <<'PY_NUMA'
import os
import re
import sys
from collections import Counter
from pathlib import Path

def expand(values):
    result = set()
    for item in values.strip().split(","):
        if item:
            first, _, last = item.partition("-")
            result.update(range(int(first), int(last or first) + 1))
    return result

system = Path("/sys/devices/system")
allowed = os.sched_getaffinity(0)
mems = next(line.split(":")[1] for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith("Mems_allowed_list:"))
nodes = {}
for node in expand(mems):
    path = system / "node" / f"node{node}"
    cpus = expand((path / "cpulist").read_text()) & allowed
    if cpus and re.search(r"MemTotal:\s+[1-9]", (path / "meminfo").read_text()):
        packages = {int((system / "cpu" / f"cpu{cpu}" / "topology/physical_package_id").read_text())
                    for cpu in cpus}
        if len(packages) == 1 and min(packages) >= 0:
            nodes[node] = (packages.pop(), len(cpus))
assigned = Counter()
split = sys.argv.index("--")
active = {int(index) for index in sys.argv[1:split]}
for index, device in enumerate(sys.argv[split + 1:]):
    if index not in active:
        print("-")
        continue
    local = set()
    for subsystem in ("ubcore", "uburma"):
        path = Path("/sys/class") / subsystem / device / "device/numa_node"
        if path.is_file():
            node = int(path.read_text())
            if node >= 0:
                local.add(node)
    match = re.fullmatch(r"udmac(\d+)d\d+e\d+", device)
    candidates = [node for node in nodes if match and nodes[node][0] == int(match[1])]
    if len(local) == 1 and next(iter(local)) in candidates:
        node = next(iter(local))
    elif not local and candidates:
        node = min(candidates, key=lambda node: ((assigned[node] + 1) / nodes[node][1], node))
    else:
        print(f"{device}: no verified allowed NUMA placement, leaving unbound", file=sys.stderr)
        print("-")
        continue
    assigned[node] += 1
    print(node)
PY_NUMA
)"
  auto_nodes="$(printf '%s\n' "$placement" | paste -sd, -)"
  set -- "$1" "${2:-}" "$auto_nodes" "$auto_nodes" "${5:-}" "${6:-}" "${7:-}"
fi
if [[ -n "${3:-}${4:-}" ]]; then
  IFS=',' read -r -a cpu_nodes <<< "${3:-}"
  IFS=',' read -r -a memory_nodes <<< "${4:-}"
  if [[ "${#cpu_nodes[@]}" != 8 || "${#memory_nodes[@]}" != 8 ]]; then
    echo "Provide eight CPU nodes and eight memory nodes, in service port order." >&2
    exit 2
  fi
  for i in "${service_indices[@]}"; do
    cpu="${cpu_nodes[$i]}"
    mem="${memory_nodes[$i]}"
    if [[ "$cpu" == - && "$mem" == - ]]; then continue; fi
    if [[ ! "$cpu" =~ ^[0-9]+$ || ! "$mem" =~ ^[0-9]+$ ]] ||
       ! numactl --cpunodebind="$cpu" --membind="$mem" true; then
      echo "Invalid or unavailable NUMA binding for port $((28880 + i)): CPU=$cpu MEM=$mem" >&2
      exit 2
    fi
  done
fi
if [[ -n "$pin_cores" ]]; then
  # Validate all active routes before creating a log directory or reserving huge pages.
  active_nodes=()
  for i in "${service_indices[@]}"; do active_nodes+=("${cpu_nodes[$i]}"); done
  placement="$(python3 "$affinity" plan "$pin_cores" "${active_nodes[@]}")"
  IFS=$'\n' read -r -d '' -a masks <<< "$placement" || true
  for j in "${!service_indices[@]}"; do cpu_lists[${service_indices[$j]}]="${masks[$j]}"; done
fi
gather_args=()
if [[ -n "${5:-}" ]]; then
  [[ "$5" =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] || { echo 'Expected gather threads in 1..64' >&2; exit 2; }
  gather_args+=(--gather-threads "$5")
fi
if [[ -n "${6:-}" ]]; then
  case "$6" in
    adaptive|active|passive) gather_args+=(--gather-mode "$6") ;;
    *) echo 'Expected gather mode adaptive, active or passive' >&2; exit 2 ;;
  esac
fi
if [[ -n "${2:-}" ]]; then
  mkdir -p "$(dirname "$2")"
  mkdir "$2"
  log_dir="$(cd "$2" && pwd)"
else
  log_dir="$(mktemp -d "/tmp/kvaf-pages-${mode}-$(date +%Y%m%d_%H%M%S)-XXXXXX")"
fi
page_modes=(thp thp thp thp thp thp thp thp)
if [[ -n "${7:-}" ]]; then
  if [[ "$mode" != thp ]]; then
    echo "HUGETLB_PAGES requires thp mode" >&2
    exit 2
  fi
  selected_nodes=()
  for i in "${service_indices[@]}"; do selected_nodes+=("${memory_nodes[$i]}"); done
  placement="$(python3 - "$7" "$hugetlb_size_kib" "$route_plan" "${selected_nodes[@]}" <<'PY_HUGETLB'
import re
import sys
import threading
import time
from decimal import Decimal, ROUND_CEILING
from collections import Counter
from pathlib import Path

budget, requested_kib, route_plan, *nodes = sys.argv[1:]
if budget != "auto" and not re.fullmatch(r"[1-9][0-9]*", budget):
    sys.exit("HUGETLB_PAGES must be a positive page count per service")
if any(not node.isdecimal() for node in nodes):
    sys.exit("Explicit HugeTLB requires a verified memory NUMA node for every service")

routes = {}
for line in route_plan.splitlines():
    port, ddr, plus_one, backend, decode, batch = line.split()
    routes.setdefault(int(port), []).append((Decimal(ddr), plus_one == "true", backend, decode, int(batch)))

def pages_for_worker(config, page_bytes):
    ddr, plus_one, backend, decode, batch = config
    if not ddr.is_finite() or ddr <= 0:
        sys.exit("KVAF DDR budget must be finite and positive")
    # +1 packs four layers into a block with four times as many 656-byte
    # slots. Its Gather workspaces still transfer one layer at a time.
    widths = (1,) if plus_one else (1, 4)
    aiv_gather = backend in {"auto", "aiv_gather"}
    aicpu_gather = backend in {"gather_read", "aicpu_gather"} or (backend == "auto" and decode == "batch_get")
    cache_pages = int((ddr * (1 << 30) / page_bytes).to_integral_value(rounding=ROUND_CEILING)) + 1
    gather_pages = 0
    # At most eight Gather execution workers on this SDK. Round each
    # separately mapped workspace up to a whole HugeTLB page.
    # Auto may keep both providers alive for different graph sizes. With +1
    # the packed region reuses its AICPU session for followers.
    gather_widths = widths * (int(aiv_gather) + int(aicpu_gather))
    if plus_one:
        gather_widths += (1,) * (1 + int(aiv_gather))
    for width in gather_widths:
        workers = 8
        slots = 65536 // workers
        staging = ((656 * width * slots + 63) // 64) * 64
        descriptors = 64 + slots * 16
        size = workers * (staging + descriptors + 64) + 128
        gather_pages += (size + page_bytes - 1) // page_bytes
    # One autotune session per worker runs before the business sessions.
    # Bound the touched pages by one distinct block per synthetic miss.
    probe_pages = 0
    if backend == "auto":
        block_bytes = max(widths) * 656 * 128
        slot_bytes = (block_bytes + 4095) // 4096 * 4096
        probe_bytes = batch * 410 * slot_bytes
        probe_pages = (probe_bytes + page_bytes - 1) // page_bytes + gather_pages
    return max(cache_pages + gather_pages, probe_pages), cache_pages, gather_pages

plans = {}
for node, services in Counter(nodes).items():
    root = Path(f"/sys/devices/system/node/node{node}/hugepages")
    pools = []
    for path in root.glob("hugepages-*kB"):
        match = re.fullmatch(r"hugepages-(\d+)kB", path.name)
        if match:
            kib = int(match[1])
            if kib > 0 and kib & (kib - 1) == 0:
                pools.append((kib, path))
    if requested_kib:
        pools = [(kib, path) for kib, path in pools if kib == int(requested_kib)]
    if not pools:
        sys.exit(f"NUMA node {node}: no supported HugeTLB pool for {requested_kib or 'automatic size'} KiB")
    kib, pool = max(pools)
    # KVAF accepts power-of-two sizes with binary units.
    size, unit = kib, "k"
    for suffix in ("m", "g", "t", "p", "e"):
        if size % 1024:
            break
        size //= 1024
        unit = suffix
    required = 0
    if budget == "auto":
        for port, bound_node in zip(sorted(routes), nodes, strict=True):
            if bound_node != node:
                continue
            estimates = [pages_for_worker(config, kib * 1024) for config in routes[port]]
            port_pages = sum(item[0] for item in estimates)
            required += port_pages
            print(f"Port {port}: NUMA {node}, workers={len(estimates)}, "
                  f"DDR<={sum(item[1] for item in estimates)} pages, "
                  f"Gather<={sum(item[2] for item in estimates)} pages, budget={port_pages} pages",
                  file=sys.stderr, flush=True)
    else:
        required = services * int(budget)
    plans[node] = (pool, required, f"hugetlb-{size}{unit}")

print(f"HugeTLB preflight: {len(nodes)} services, {budget} pages per service", file=sys.stderr, flush=True)
def reserve(node, pool, required, page_mode):
    try:
        reserved = pool / "nr_hugepages"
        free = pool / "free_hugepages"
        current_free = int(free.read_text())
        deficit = max(required - current_free, 0)
        label = f"NUMA node {node}: {page_mode}"
        print(f"{label} required={required} free={current_free} add={deficit} pages",
              file=sys.stderr, flush=True)
        if deficit:
            target = int(reserved.read_text()) + deficit
            started = time.monotonic()
            done = threading.Event()

            def report_wait():
                while not done.wait(5):
                    elapsed = time.monotonic() - started
                    try:
                        observed = int(free.read_text())
                        progress = f"free={observed} required={required} remaining={max(required - observed, 0)} pages"
                    except (OSError, ValueError) as exc:
                        progress = f"page counters unavailable: {exc}"
                    print(f"{label} {progress} (kernel write pending {elapsed:.0f}s)",
                          file=sys.stderr, flush=True)

            heartbeat = threading.Thread(target=report_wait, daemon=True)
            heartbeat.start()
            try:
                reserved.write_text(f"{target}\n")
            finally:
                done.set()
                heartbeat.join()
        actual = int(free.read_text())
    except OSError as exc:
        return f"NUMA node {node}: {page_mode} pool setup failed: {exc}"
    print(f"NUMA node {node}: {page_mode} required={required} free={actual} pages", file=sys.stderr)
    if actual < required:
        return f"NUMA node {node}: {page_mode} shortfall={required - actual} pages"
    return None

# Linux serializes resizing pools of the same page size across NUMA nodes.
for node, plan in sorted(plans.items(), key=lambda item: int(item[0])):
    error = reserve(node, *plan)
    if error:
        sys.exit(error)

for node in nodes:
    print(plans[node][2])
PY_HUGETLB
)" || exit 1
  IFS=$'\n' read -r -d '' -a selected_modes <<< "$placement" || true
  for j in "${!service_indices[@]}"; do page_modes[${service_indices[$j]}]="${selected_modes[$j]}"; done
fi
ln -sfn "$log_dir" "/tmp/kvaf-pages-${mode}-latest"
pids=()
cleanup_failed_start() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  echo "Startup failed; this run's processes stopped. Logs: $log_dir" >&2
}
trap cleanup_failed_start ERR
printf 'NPU\tPORT\tUB_DEVICE\tCPU_NODE\tMEMORY_NODE\tPID\tPAGE_MODE\n' > "$log_dir/routes.tsv"
echo "Starting ${#service_indices[@]} CPU services; logs: $log_dir" >&2
cd "$kvaf_dir"
for i in "${service_indices[@]}"; do
  port=$((28880 + i))
  numa_args=()
  if [[ -n "$pin_cores" ]]; then
    numa_args=(numactl --physcpubind="${cpu_lists[$i]}" --membind="${memory_nodes[$i]}")
    echo "Port $port NUMA ${cpu_nodes[$i]} CPUs=${cpu_lists[$i]}" | tee -a "$log_dir/affinity.log"
  elif [[ "${cpu_nodes[$i]}" != - ]]; then
    numa_args=(numactl --cpunodebind="${cpu_nodes[$i]}" --membind="${memory_nodes[$i]}")
  fi
  nohup python3 "$probe" run --mode "$mode" -- \
    ${numa_args[@]+"${numa_args[@]}"} \
    "$binary" --listen 0.0.0.0 --port "$port" \
    --ub-device "${ub_devices[$i]}" --memory-page-mode "${page_modes[$i]}" ${gather_args[@]+"${gather_args[@]}"} \
    > "$log_dir/$port.log" 2>&1 < /dev/null &
  pid=$!
  pids[$i]="$pid"
  echo "$pid" >> "$log_dir/pids"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$i" "$port" "${ub_devices[$i]}" "${cpu_nodes[$i]}" "${memory_nodes[$i]}" "$pid" "${page_modes[$i]}" \
    | tee -a "$log_dir/routes.tsv"
done
for i in "${!pids[@]}"; do
  port=$((28880 + i))
  ready=0
  for ((attempt=0; attempt<30; attempt++)); do
    kill -0 "${pids[$i]}"
    if [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then ready=1; break; fi
    sleep 1
  done
  if [[ "$ready" != 1 ]]; then
    echo "Port $port did not become ready; inspect $log_dir/$port.log" >&2
    false
  fi
done
nohup python3 "$probe" watch --pids "${pids[@]}" --seconds 86400 --output "$log_dir" \
  > "$log_dir/monitor.log" 2>&1 < /dev/null &
echo "$!" > "$log_dir/monitor.pid"
trap - ERR
numactl --hardware > "$log_dir/numa.txt"
if command -v urma_admin >/dev/null; then
  urma_admin show > "$log_dir/urma.txt" 2>&1 || true
fi
printf 'CPU services ready: mode=%s\nLogs/PIDs: %s\nMemory summary: %s/summary.log\n' "$mode" "$log_dir" "$log_dir"
echo 'Memory summary updates every 10 seconds while the vLLM service uses DDR.'
