# Adapted from https://github.com/vllm-project/vllm/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py

# SPDX-License-Identifier: Apache-2.0
#
# Tutorial: Using the Load Balance Proxy Server Example
#
# This proxy server is designed to distribute requests between multiple
# "prefiller" and "decoder" backend servers for large language model inference.
# It is useful for scaling out inference workloads and balancing load across
# multiple backend instances.
#
# Features:
# - Load balances requests to multiple prefiller and decoder servers.
# - Supports OpenAI-compatible /v1/completions and /v1/chat/completions endpoints.
# - Streams responses from backend servers to clients.
#
# Prerequisites:
# - Python 3.8+
# - Install dependencies:
#     pip install fastapi<0.124.0 httpx uvicorn vllm
#
# Step 1: Start Your Backend Servers
# ----------------------------------
# You need to have at least one prefiller and one decoder backend running.
# These can be mock servers or actual vLLM servers.
#
# For testing, you can use the provided mock server:
#
#   vllm serve --host 0.0.0.0 --port 8100 ... # Prefiller 1
#   vllm serve --host 0.0.0.0 --port 8101 ... # Prefiller 2
#   vllm serve --host 0.0.0.0 --port 8200 ... # Decoder 1
#   vllm serve --host 0.0.0.0 --port 8201 ... # Decoder 2
#
# Step 2: Start the Proxy Server
# ------------------------------
# Run the proxy server, specifying the host/port for each prefiller and decoder:
#
#   python load_balance_proxy_server_example.py \
#     --host 0.0.0.0 --port 9000 \
#     --prefiller-hosts 127.0.0.1 127.0.0.1 \
#     --prefiller-ports 8100 8101 \
#     --decoder-hosts 127.0.0.1 127.0.0.1 \
#     --decoder-ports 8200 8201
#
# This will start the proxy on port 9000, load balancing between two prefiller
# and two decoder servers.
#
# Step 3: Send a Request to the Proxy
# -----------------------------------
# You can now send OpenAI-compatible requests to the proxy. For example:
#
#   curl -X POST http://localhost:9000/v1/completions \
#     -H "Content-Type: application/json" \
#     -d '{
#           "model": "your-model",
#           "prompt": "The quick brown fox jumps over the lazy dog",
#           "max_tokens": 16
#         }'
#
# Or for chat completions:
#
#   curl -X POST http://localhost:9000/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{
#           "model": "your-model",
#           "messages": [{"role": "user", "content": "Hello!"}],
#           "max_tokens": 16
#         }'
#
# Step 4: Health Check
# --------------------
# To check if the proxy is running and see how many backend instances are
# connected, use:
#
#   curl http://localhost:9000/healthcheck
#
# This will return a JSON object with the status and the number of prefiller
# and decoder instances.
#
# Notes:
# - You can scale the number of prefiller and decoder servers as needed.
# - The proxy will round-robin requests to balance load.
# - For production, ensure your backend servers are robust and secure.
#
# For more details, see the code and comments in this file.

import argparse
import asyncio
import copy
import functools
import heapq
import ipaddress
import json
import os
import uuid
from contextlib import AsyncExitStack, aclosing, asynccontextmanager, contextmanager
from pathlib import Path

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from vllm.logger import init_logger

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import (
    BATCH_KV_TRANSFER_PARAMS,
)
from vllm_ascend.distributed.kv_transfer.kvaf.pd.observation import notify

logger = init_logger(__name__)

# Add uvloop for faster event loop if available
try:
    import uvloop

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass


class ServerState:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.url = f"http://{host}:{port}/v1"
        # Auto-completion for ipv6
        try:
            ip = ipaddress.ip_address(self.host)
            if isinstance(ip, ipaddress.IPv6Address):
                self.url = f"http://[{host}]:{port}/v1"
        except Exception:
            pass
        self.client = httpx.AsyncClient(
            timeout=None,
            base_url=self.url,
            limits=httpx.Limits(max_connections=100000, max_keepalive_connections=100000),
        )
        self.active_tokens = 0
        self.active_kv_cache = 0  # Only for prefiller
        self.active_requests = 0  # Number of active requests
        self.aborted_requests = set()  # Track aborted requests
        # Removed individual server lock - will use global locks instead


class ProxyState:
    def __init__(self, prefiller_instances, decoder_instances):
        self.prefillers: list[ServerState] = [ServerState(h, p) for h, p in prefiller_instances]
        self.decoders: list[ServerState] = [ServerState(h, p) for h, p in decoder_instances]
        self.req_to_prefiller = {}
        self.req_id_lock = asyncio.Lock()
        # Removed selection locks - no longer needed for synchronous methods

        # Initialize priority queues for efficient server selection
        # Each entry is (priority_score, server_index, server_reference)
        # Lower priority score = higher priority (less loaded)
        self.prefiller_heap = [(0, i, server) for i, server in enumerate(self.prefillers)]
        self.decoder_heap = [(0, i, server) for i, server in enumerate(self.decoders)]
        heapq.heapify(self.prefiller_heap)
        heapq.heapify(self.decoder_heap)
        self.req_id_future = {}
        self.req_data_dict = {}
        self.metaserver_expected_ids = {}
        self.metaserver_params = {}
        self.metaserver_ready_events = {}
        self.metaserver_dispatch_tasks = {}
        self.draining_prefills = set()
        self.metaserver_lock = asyncio.Lock()
        self.waiting_for_decode = {}
        self.request_observer = None
        self.decode_batch_settings = None
        self.decode_batch_registry = None
        self.decode_batch_metadata_url = None

    def _update_prefiller_priority(self, server_idx: int):
        """Update the priority of a prefiller server in the heap."""
        server = self.prefillers[server_idx]
        # Priority based on active_tokens and active_kv_cache
        priority = server.active_tokens + server.active_kv_cache * 0.3
        # Remove old entry and add new one
        self.prefiller_heap = [(p, i, s) for p, i, s in self.prefiller_heap if i != server_idx]
        heapq.heappush(self.prefiller_heap, (priority, server_idx, server))  # type: ignore

    def _update_decoder_priority(self, server_idx: int):
        """Update the priority of a decoder server in the heap."""
        server = self.decoders[server_idx]
        priority = server.active_tokens
        # Remove old entry and add new one
        self.decoder_heap = [(p, i, s) for p, i, s in self.decoder_heap if i != server_idx]
        heapq.heappush(self.decoder_heap, (priority, server_idx, server))  # type: ignore

    def abort_prefiller_request(self, server_idx: int, request_id):  # Changed to synchronous
        """
        Mark a request as aborted. This will helps to release kv cache in
        prefiller node.
        """
        # No lock needed - atomic operation
        self.prefillers[server_idx].aborted_requests.add(request_id)

    def acquire_aborted_prefiller_requests(self, server_idx: int):  # Changed to synchronous
        """
        Get the set of aborted requests and clear it.
        This is used to release kv cache in prefiller node.
        """
        # No lock needed - atomic operation
        aborted_requests = self.prefillers[server_idx].aborted_requests.copy()
        self.prefillers[server_idx].aborted_requests.clear()
        return aborted_requests

    async def next_req_id(self):
        async with self.req_id_lock:
            return str(uuid.uuid4())

    def register_request_batch(self, parent_request_id, request_ids, req_data, request_length, api):
        request_record = (copy.deepcopy(req_data), request_length, api, parent_request_id)
        for request_id in request_ids:
            self.req_data_dict[request_id] = request_record
        self.metaserver_expected_ids[parent_request_id] = tuple(request_ids)
        self.metaserver_params[parent_request_id] = {}
        self.metaserver_ready_events[parent_request_id] = asyncio.Event()

    async def cleanup_request_batch(self, parent_request_id):
        async with self.metaserver_lock:
            request_ids = self.metaserver_expected_ids.pop(parent_request_id, ())
            for request_id in request_ids:
                self.req_data_dict.pop(request_id, None)
            self.metaserver_params.pop(parent_request_id, None)
            ready = self.metaserver_ready_events.pop(parent_request_id, None)
            if ready is not None:
                # Wake a partially assembled prompt list on disconnect. Once
                # dispatched, P owns its source leases and must drain normally.
                ready.set()
            task = self.metaserver_dispatch_tasks.pop(parent_request_id, None)
            if task is not None and not task.done():
                # asyncio.shield does not keep a strong reference if the
                # metaserver HTTP caller disconnects as well.
                self.draining_prefills.add(task)
                task.add_done_callback(self.draining_prefills.discard)

    def select_prefiller(self, token_count):  # Changed to synchronous
        # No lock needed - entire function is atomic
        if not self.prefiller_heap:
            raise RuntimeError("No prefiller servers available")

        priority, chosen, server = heapq.heappop(self.prefiller_heap)

        # Update the chosen server atomically
        self.prefillers[chosen].active_tokens += token_count
        self.prefillers[chosen].active_kv_cache += token_count

        # Update priority and re-add to heap
        self._update_prefiller_priority(chosen)

        return chosen

    def release_prefiller(self, idx, token_count):  # Changed to synchronous
        # No lock needed - atomic operation
        self.prefillers[idx].active_tokens -= token_count
        # Update priority queue after releasing
        self._update_prefiller_priority(idx)

    def release_prefiller_kv(self, idx, token_count):  # Changed to synchronous
        # No lock needed - atomic operation
        if self.prefillers[idx].active_kv_cache > 0:
            self.prefillers[idx].active_kv_cache -= token_count
        # Update priority queue after releasing
        self._update_prefiller_priority(idx)

    def select_decoder(self, token_count):  # Changed to synchronous
        # No lock needed - entire function is atomic
        if not self.decoder_heap:
            raise RuntimeError("No decoder servers available")

        priority, chosen, server = heapq.heappop(self.decoder_heap)

        # Update the chosen server atomically
        self.decoders[chosen].active_tokens += token_count

        # Update priority and re-add to heap
        self._update_decoder_priority(chosen)

        return chosen

    def release_decoder(self, idx, token_count):  # Changed to synchronous
        # No lock needed - atomic operation
        self.decoders[idx].active_tokens -= token_count
        # Update priority queue after releasing
        self._update_decoder_priority(idx)

    # Omni_infer's calculate_input_scores function
    def calculate_prefill_scores(self, request_length: int) -> float:
        length_score = request_length / 4.0
        input_score = length_score * 0.0345 + 120.0745
        return input_score

    def calculate_decode_scores(self, request_length: int) -> float:
        return request_length


proxy_state = None


def _validate_host(host: str, arg_name: str, index: int) -> None:
    """Validate that a host argument is a well-formed IP address or hostname.

    Catches shell-escaping typos where a missing space before a line-continuation
    backslash concatenates adjacent values (e.g. ``192.0.0.3\\n192.0.0.3``).
    """
    # A valid IP (IPv4/IPv6) is accepted as-is.
    try:
        ipaddress.ip_address(host)
        return
    except ValueError:
        pass
    # A non-IP value whose labels are all digits is almost always a shell-escaping
    # typo that concatenated two hosts (e.g. "192.0.0.3192.0.0.3"); anything else
    # is treated as a hostname.
    if host and not all(label.isdigit() for label in host.split(".")):
        return
    hint = (
        "looks like a concatenated IP address; check for missing whitespace before line-continuation backslashes"
        if host
        else "must be a valid IP or hostname"
    )
    raise ValueError(f"Invalid host {host!r} in {arg_name}[{index}]: {hint}")


def _validate_hosts(hosts: list, arg_name: str) -> None:
    """Validate every host in *hosts*, raising ValueError on the first
    malformed entry."""
    for i, host in enumerate(hosts):
        _validate_host(host, arg_name, i)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--prefiller-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--prefiller-ports", type=int, nargs="+", default=[8001])
    parser.add_argument("--decoder-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--decoder-ports", type=int, nargs="+", default=[8002])
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum HTTP attempts, including the first")
    parser.add_argument(
        "--first-response-timeout",
        type=int,
        default=0,
        help="Seconds for the first Decode body including queueing, also used for Prefill HTTP I/O (0 disables)",
    )
    parser.add_argument(
        "--retry-delay", type=float, default=0.001, help="Base delay (seconds) for exponential backoff retries"
    )
    args = parser.parse_args(argv)
    if args.max_retries < 1 or args.first_response_timeout < 0:
        parser.error("--max-retries must be positive and --first-response-timeout must be non-negative")
    logger.info(
        "Decoder hosts will access Proxy host:port/metaserver, ensure that %s can access %s:%s/metaserver",
        set(args.decoder_hosts),
        args.host,
        args.port,
    )
    # Wildcard address is not allowed for layerwise connector
    if args.host in ["0.0.0.0", "::", "0:0:0:0:0:0:0:0"]:
        raise ValueError(
            f"Decoder hosts will access Proxy host:port/metaserver, to avoid configuration errors, "
            f"the Wildcard Address {args.host} is not allowed for proxy"
        )
    # Validate host arguments so that shell-escaping typos
    # (e.g. "192.0.0.3\\n192.0.0.3") are caught early with a clear
    # message rather than producing a confusing runtime failure.
    _validate_hosts(args.prefiller_hosts, "--prefiller-hosts")
    _validate_hosts(args.decoder_hosts, "--decoder-hosts")
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError("Number of prefiller hosts must match number of prefiller ports")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))
    return args


@asynccontextmanager
async def lifespan(app: FastAPI):
    from vllm_ascend.distributed.kv_transfer.kvaf.pd.decode_batch import (
        CONFIG_FILE_NAME,
        CONTROL_PATH,
        HOT_KV_CAPABILITY,
        Registry,
        load_settings,
    )

    global proxy_state
    proxy_state = ProxyState(global_args.prefiller_instances, global_args.decoder_instances)
    try:
        decode = load_settings(Path(__file__).resolve().parents[2] / "scripts" / CONFIG_FILE_NAME)
        if decode.enabled:
            if len(proxy_state.decoders) != 1:
                raise ValueError("synchronized Decode requires one D API endpoint routing all D ranks")
            decoder = proxy_state.decoders[0]
            try:
                response = await decoder.client.get(
                    CONTROL_PATH.removeprefix("/v1") + "/capacity",
                    headers={"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"},
                    timeout=5,
                )
                response.raise_for_status()
                capacity = response.json()
            except (httpx.HTTPError, ValueError) as error:
                raise RuntimeError(
                    "Cannot discover D scheduler capacity. Start D with DecoderCapacityMiddleware before Proxy."
                ) from error
            if not isinstance(capacity, dict):
                raise ValueError("invalid D capacity response")
            decode = decode.with_capacity(capacity)
            proxy_state.decode_batch_metadata_url = decoder.url.removesuffix("/v1")
            proxy_state.decode_batch_settings = decode
            proxy_state.decode_batch_registry = Registry(decode, hot_kv_stats=capacity.get(HOT_KV_CAPABILITY) is True)
        print(
            f"Initialized {len(proxy_state.prefillers)} prefill clients and {len(proxy_state.decoders)} decode clients."
        )
        yield
    finally:
        if proxy_state.decode_batch_registry is not None:
            await proxy_state.decode_batch_registry.close()
        for server in (*proxy_state.prefillers, *proxy_state.decoders):
            await server.client.aclose()


async def listen_for_disconnect(request: Request) -> None:
    """Return if a disconnect message is received"""
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            break


def with_cancellation(handler_func):
    @functools.wraps(handler_func)
    async def wrapper(*args, **kwargs):
        request = kwargs["request"]
        handler_task = asyncio.create_task(handler_func(*args, **kwargs))
        cancellation_task = asyncio.create_task(listen_for_disconnect(request))
        done, pending = await asyncio.wait([handler_task, cancellation_task], return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if handler_task in done:
            return handler_task.result()
        return None

    return wrapper


app = FastAPI(lifespan=lifespan)


@app.get("/v1/kvaf-decode-batch")
async def decode_batch_info():
    settings = proxy_state.decode_batch_settings
    if settings is None or proxy_state.decode_batch_registry is None or proxy_state.decode_batch_registry.closed:
        return {"enabled": False}
    return dict(
        enabled=True,
        coordination="proxy",
        dp_size=settings.dp_size,
        max_batch_size=settings.max_batch_size,
        timeout_seconds=settings.timeout_seconds,
        metadata_base_url=proxy_state.decode_batch_metadata_url,
        tensor_parallel_size=1,
        first_step_reporting=True,
        hot_kv_reporting=proxy_state.decode_batch_registry.hot_kv_stats,
    )


@app.get("/v1/kvaf-decode-batch/groups/{identity}")
async def decode_batch_group(identity: str):
    registry = proxy_state.decode_batch_registry
    if registry is None:
        raise HTTPException(status_code=409, detail="Proxy decode batch gate is disabled")
    try:
        return await registry.status(identity)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="unknown decode batch group") from error


@app.post("/v1/kvaf-decode-batch/ready")
@app.post("/v1/kvaf-decode-batch/scheduled")
@app.post("/v1/kvaf-decode-batch/hot-kv")
async def decode_batch_control(request: Request):
    registry = proxy_state.decode_batch_registry
    if registry is None:
        raise HTTPException(status_code=409, detail="Proxy decode batch gate is disabled")
    from vllm_ascend.distributed.kv_transfer.kvaf.pd.decode_batch import MAX_MESSAGE_BYTES

    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_MESSAGE_BYTES:
            raise HTTPException(status_code=413, detail="decode batch message budget exceeded")
        data.extend(chunk)
    try:
        message = json.loads(data)
        if not isinstance(message, dict):
            raise ValueError("decode batch message must be an object")

        if request.url.path.endswith("/hot-kv"):
            return await registry.hot_kv(message)
        if request.url.path.endswith("/scheduled"):
            return await registry.scheduled(message)

        @with_cancellation
        async def wait_ready(request: Request):
            return await registry.arrive(message)

        # Consume the complete control body before the existing disconnect
        # listener starts, so it cannot steal streaming request-body chunks.
        return await wait_ready(request=request)
    except (ValueError, KeyError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def request_observer():
    # Optional object extension; the ordinary Proxy creates no capture resources.
    return getattr(proxy_state, "request_observer", None)


async def send_request_to_service(
    client: httpx.AsyncClient,
    prefiller_id: int,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
    timeout: int = 0,
):
    proxy_state.acquire_aborted_prefiller_requests(prefiller_id)
    req_data = req_data.copy()
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    req_data["min_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}", "X-Request-Id": request_id}
    generation = req_data["kv_transfer_params"].get("kvaf_generation")
    observer = request_observer()
    for attempt in range(1, max_retries + 1):
        token, observed_success = None, False
        if observer is not None:
            notify(observer, "point", name="PROXY_PREFILL_HTTP_DISPATCHED", parent=request_id)
            token = notify(observer, "begin", name="Proxy.prefill_http", parent=request_id)
        try:
            response = await client.post(endpoint, json=req_data, headers=headers, timeout=timeout or None)
            response.raise_for_status()
            if request_id in proxy_state.req_id_future:
                result_future = proxy_state.req_id_future[request_id]
                result_future.set_result(response.json()["kv_transfer_params"])
            observed_success = True
            return
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            # P may already own the destination lease after a lost reply.
            # A second producer must never write the same generation.
            unsent = isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
            logger.warning(
                "Prefill HTTP failed request=%s generation=%s attempt=%d unsent=%s error=%s",
                request_id,
                generation,
                attempt,
                unsent,
                e,
            )
            if attempt >= max_retries or (generation and not unsent):
                raise
            await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
        finally:
            if observer is not None:
                notify(observer, "end", token=token, success=observed_success)


@contextmanager
def _wait_for_first_body(request_id, timeout):
    """Keep the deadline and any P failure local to this Decode attempt."""
    failure = None
    with anyio.move_on_after(timeout or None) as scope:

        def fail(reason):
            nonlocal failure
            failure = reason
            scope.cancel()

        proxy_state.waiting_for_decode[request_id] = fail
        try:
            yield
        finally:
            proxy_state.waiting_for_decode.pop(request_id, None)
    if failure is not None:
        raise RuntimeError(failure)
    if scope.cancel_called:
        raise TimeoutError(f"Decode first response deadline expired after {timeout}s")


async def stream_service_response_with_retry(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    *,
    renew_request,
    max_retries: int,
    base_delay: float,
    first_response_timeout: int,
):
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
    spec = req_data["kv_transfer_params"].get("kvaf_decode_batch")
    if spec is not None:
        headers["X-data-parallel-rank"] = str(spec["rank"])
        max_retries = 1  # A synchronized cohort slot can only be submitted once.
    observer = request_observer()
    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            request_id = await renew_request("http_retry")
            await asyncio.sleep(base_delay * (2 ** (attempt - 2)))
        headers["X-Request-Id"] = request_id
        token, observed_success, first_chunk_sent = None, False, False
        if observer is not None:
            notify(observer, "point", name="PROXY_DECODE_HTTP_DISPATCHED", parent=request_id)
            token = notify(observer, "begin", name="Proxy.decoder_http_stream", parent=request_id)
        try:
            async with AsyncExitStack() as stack:
                # A 200 response header can precede remote KV admission. Only
                # bound the wait up to the first body byte, never token gaps.
                with _wait_for_first_body(request_id, first_response_timeout):
                    response = await stack.enter_async_context(
                        client.stream("POST", endpoint, json=req_data, headers=headers)
                    )
                    response.raise_for_status()
                    chunks = response.aiter_bytes()
                    first = await anext(chunks, None)
                if first is None:
                    raise httpx.RemoteProtocolError("Decode closed without a response body")
                if observer is not None:
                    notify(observer, "point", name="PROXY_FIRST_BODY_CHUNK", parent=request_id)
                first_chunk_sent = True
                yield first
                async for chunk in chunks:
                    yield chunk
                observed_success = True
                return
        except (httpx.RequestError, httpx.HTTPStatusError) as error:
            logger.warning(
                "Decode HTTP failed request=%s attempt=%d first_body_sent=%s error=%s",
                request_id,
                attempt,
                first_chunk_sent,
                error,
            )
            if first_chunk_sent or attempt >= max_retries:
                raise
        finally:
            if observer is not None:
                notify(observer, "end", token=token, success=observed_success)


def get_api_request_id(api, req_id, prompt_idx=0):
    if api == "/completions":
        return f"cmpl-{req_id}-{prompt_idx}"
    elif api == "/chat/completions":
        return "chatcmpl-" + req_id


def get_api_request_ids(api, req_id, req_data):
    if api != "/completions":
        return [get_api_request_id(api, req_id)]

    prompt = req_data.get("prompt")
    # A list[int] is one tokenized prompt. A list[str] or list[list[int]] is
    # expanded by vLLM into one child request per entry.
    is_token_ids = isinstance(prompt, list) and all(isinstance(token, int) for token in prompt)
    prompt_count = len(prompt) if isinstance(prompt, list) and prompt and not is_token_ids else 1
    return [get_api_request_id(api, req_id, prompt_idx) for prompt_idx in range(prompt_count)]


class _DecodeResponse(StreamingResponse):
    """Release the admission even if ASGI fails before iterating the first chunk."""

    def __init__(self, stream, media_type, release):
        super().__init__(stream, media_type=media_type)
        self.release = release

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await self.release()


async def _handle_completions(api: str, request: Request):
    decode_spec = None
    registry = proxy_state.decode_batch_registry
    accepted = False
    if registry is not None:
        try:
            decode_spec = proxy_state.decode_batch_settings.parse_header(request.headers.get("X-KVAF-Decode-Batch"))
        except (ValueError, TypeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    observer = request_observer()
    entered = notify(observer, "clock") if observer is not None else None
    request_id = decoder_idx = None
    try:
        req_data = await request.json()
        req_body = await request.body()
        request_length = len(req_body)
        request_id = await proxy_state.next_req_id()
        request_ids_api = get_api_request_ids(api, request_id, req_data)
        if decode_spec is not None and len(request_ids_api) != 1:
            raise HTTPException(status_code=400, detail="decode batch mode requires one prompt per HTTP request")
        if decode_spec is not None:
            try:
                await registry.accept(decode_spec, request_ids_api[0])
                accepted = True
            except (ValueError, RuntimeError) as error:
                raise HTTPException(status_code=409, detail=str(error)) from error

        def register_attempt(ids, started):
            proxy_state.register_request_batch(request_id, ids, req_data, request_length, api)
            if observer is not None:
                notify(
                    observer,
                    "bind",
                    parent=request_id,
                    requests=ids,
                    entered_ns=started,
                    request_phase=request.headers.get("X-KVAF-Request-Phase", "unknown"),
                )

        async def close_attempt():
            await proxy_state.cleanup_request_batch(request_id)
            if observer is not None:
                notify(observer, "point", name="PROXY_STREAM_CLOSED", parent=request_id)
                notify(observer, "release", parent=request_id)

        async def release():
            nonlocal decoder_idx
            if decoder_idx is None:
                return
            proxy_state.release_decoder(decoder_idx, decoder_score)
            decoder_idx = None
            with anyio.CancelScope(shield=True):
                await close_attempt()
                if decode_spec is not None:
                    await registry.abort(decode_spec, "D stream ended before synchronized Decode release")

        async def renew_request(reason):
            # D owns destinations by external request ID, even after HTTP
            # cancellation. Never let a retry inherit that allocation or task.
            nonlocal request_id
            previous = request_id
            await close_attempt()
            request_id = await proxy_state.next_req_id()
            register_attempt(get_api_request_ids(api, request_id, req_data), None)
            if observer is not None:
                notify(observer, "point", name="PROXY_DECODER_SELECTED", parent=request_id)
            logger.warning("New Decode attempt reason=%s previous=%s request=%s", reason, previous, request_id)
            return request_id

        register_attempt(request_ids_api, entered)
        req_data["kv_transfer_params"] = {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "metaserver": f"http://{global_args.host}:{global_args.port}/v1/metaserver",
        }
        if decode_spec is not None:
            settings = registry.settings
            if settings.proxy_url:
                req_data["kv_transfer_params"]["metaserver"] = settings.proxy_url.rstrip("/") + "/v1/metaserver"
            req_data["kv_transfer_params"]["kvaf_decode_batch"] = decode_spec
            req_data["kv_transfer_params"]["kvaf_decode_batch_timeout"] = settings.timeout_seconds
        # Select decoder
        decoder_score = proxy_state.calculate_decode_scores(request_length)
        logger.debug("Decoder score: %f", decoder_score)
        # Use the prefiller's kv_transfer_params to select decoder
        decoder_idx = proxy_state.select_decoder(decoder_score)
        decoder = proxy_state.decoders[decoder_idx]
        if observer is not None:
            notify(observer, "point", name="PROXY_DECODER_SELECTED", parent=request_id)

        # Record request info for recompute
        stream_flag = bool(req_data.get("stream", False))
        chat_flag = "messages" in req_data
        if "prompt" in req_data:
            origin_prompt = req_data["prompt"]
        elif chat_flag:
            messages = req_data["messages"]
            origin_prompt = messages[0].get("content", "")
        else:
            origin_prompt = ""
        # refer to vLLM sampling_params: max_token default value
        origin_max_tokens = req_data.get("max_tokens", 16)

        async def generate_stream():
            generated_token = ""
            retry_count = 0
            retry = True
            completion_tokens = 0
            # Only one await per chunk, minimal logic in loop
            try:
                while retry:
                    if retry_count:
                        await renew_request("recomputed")
                    retry = False
                    stream = stream_service_response_with_retry(
                        decoder.client,
                        api,
                        req_data,
                        request_id=request_id,
                        renew_request=renew_request,
                        max_retries=global_args.max_retries,
                        base_delay=global_args.retry_delay,
                        first_response_timeout=global_args.first_response_timeout,
                    )
                    async with aclosing(stream):
                        async for chunk in stream:
                            try:
                                chunk_str = chunk.decode("utf-8").strip()
                            except UnicodeDecodeError:
                                logger.debug("Skipping chunk: %s", chunk)
                                yield chunk
                                continue
                            if not chunk_str:
                                continue
                            if chunk_str.startswith("data: "):
                                chunk_str = chunk_str[len("data: ") :]
                            try:
                                chunk_json = json.loads(chunk_str)
                            except json.JSONDecodeError:
                                # if chunk is [done], skip it.
                                logger.debug("Skipping chunk: %s", chunk_str)
                                yield chunk
                                continue
                            choices = chunk_json.get("choices", [])
                            if not choices:
                                yield chunk
                                continue

                            choice = choices[0]
                            delta = choice.get("delta") or {}
                            message = choice.get("message") or {}
                            content = delta.get("content") or message.get("content") or choice.get("text") or ""
                            generated_token += content

                            stop_reason = choice.get("stop_reason")
                            usage = chunk_json.get("usage", {})
                            completion_tokens = (
                                (completion_tokens + 1)
                                if stream_flag
                                else (completion_tokens + usage.get("completion_tokens"))
                            )
                            if stop_reason == "recomputed":
                                if decode_spec is not None:
                                    raise RuntimeError("D requested recompute during a synchronized Decode wave")
                                if observer is not None:
                                    notify(observer, "point", name="PROXY_RECOMPUTE", parent=request_id)
                                retry = True
                                retry_count += 1
                                if chat_flag:
                                    messages[0]["content"] = (
                                        origin_prompt
                                        + ([{"type": "text", "text": generated_token}] if generated_token else [])
                                        if isinstance(origin_prompt, list)
                                        else (origin_prompt or "") + generated_token
                                    )
                                else:
                                    req_data["prompt"] = origin_prompt + generated_token
                                req_data["max_tokens"] = origin_max_tokens - completion_tokens + retry_count
                                break
                            if retry_count > 0 and not stream_flag:
                                if chat_flag:
                                    choice["message"]["content"] = generated_token
                                else:
                                    choice["text"] = generated_token
                                chunk = json.dumps(chunk_json).encode("utf-8")
                            yield chunk
            except Exception:
                # The ASGI response may already be open. A truncated 200 must
                # not look like a normally completed generation to the client.
                destinations = [
                    (child, data.get("kvaf_generation"), data.get("remote_host"), data.get("remote_port"))
                    for child, data in proxy_state.metaserver_params.get(request_id, {}).items()
                ]
                logger.exception(
                    "Decode stream failed decoder=%s request=%s destinations=%s", decoder.url, request_id, destinations
                )
                raise
            finally:
                await release()

        media_type = "text/event-stream" if stream_flag else "application/json"
        return _DecodeResponse(generate_stream(), media_type, release)
    except (Exception, asyncio.CancelledError):
        if decoder_idx is not None:
            proxy_state.release_decoder(decoder_idx, decoder_score)
        with anyio.CancelScope(shield=True):
            if request_id is not None:
                if observer is not None:
                    notify(observer, "failed", name="PROXY_HANDLER_FAILED", parent=request_id)
                await proxy_state.cleanup_request_batch(request_id)
                if observer is not None:
                    notify(observer, "release", parent=request_id)
            if accepted:
                await registry.abort(decode_spec, "Proxy request failed before synchronized Decode release")
        raise


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck():
    return {
        "status": "ok",
        "prefill_instances": len(proxy_state.prefillers),
        "decode_instances": len(proxy_state.decoders),
    }


@app.post("/reset_prefix_cache")
async def reset_prefix_cache(request: Request):
    params = dict(request.query_params)
    failures = []
    for client, base_url in [
        (s.client, f"http://{s.host}:{s.port}") for s in proxy_state.prefillers + proxy_state.decoders
    ]:
        try:
            resp = await client.post(f"{base_url}/reset_prefix_cache", params=params)
            resp.raise_for_status()
        except Exception as e:
            logger.error("reset_prefix_cache failed for %s: %s", base_url, e)
            failures.append(base_url)
    if failures:
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=500, content={"failed": failures})
    from fastapi.responses import Response as FastAPIResponse

    return FastAPIResponse(status_code=200)


async def dispatch_prefill_batch(
    req_data,
    request_length,
    api,
    parent_request_id,
    expected_request_ids,
    params_by_request_id,
):
    observer = request_observer()
    if observer is not None:
        notify(observer, "point", name="PROXY_PREFILL_TASK_STARTED", parent=parent_request_id)
    prefiller_score = proxy_state.calculate_prefill_scores(request_length)
    logger.debug("Request length: %s, Prefiller score: %s", request_length, prefiller_score)
    prefiller_idx = proxy_state.select_prefiller(prefiller_score)
    try:
        prefiller = proxy_state.prefillers[prefiller_idx]
        req_data = copy.deepcopy(req_data)
        if len(expected_request_ids) == 1:
            req_data["kv_transfer_params"] = params_by_request_id[expected_request_ids[0]]
        else:
            # vLLM expands a completion prompt list into cmpl-<parent>-N child
            # requests. Preserve the per-child D endpoint/cache metadata while
            # issuing the original prompt list to P exactly once.
            kv_transfer_params = copy.deepcopy(params_by_request_id[expected_request_ids[0]])
            kv_transfer_params[BATCH_KV_TRANSFER_PARAMS] = {
                request_id: params_by_request_id[request_id] for request_id in expected_request_ids
            }
            req_data["kv_transfer_params"] = kv_transfer_params
        logger.debug("Using prefill prefiller.url=%r req_data=%r", prefiller.url, req_data)
        await send_request_to_service(
            prefiller.client,
            prefiller_idx,
            api,
            req_data,
            parent_request_id,
            max_retries=global_args.max_retries,
            base_delay=global_args.retry_delay,
            timeout=global_args.first_response_timeout,
        )
    finally:
        proxy_state.release_prefiller(prefiller_idx, prefiller_score)
        proxy_state.release_prefiller_kv(prefiller_idx, prefiller_score)


def _prefill_finished(parent, task):
    # The D scheduler treats a legacy HTTP error as delivered. Interrupt
    # only this attempt's first-body wait if P could not accept its KV task.
    if task.cancelled() or task.exception() is not None:
        fail = proxy_state.waiting_for_decode.get(parent)
        if fail is not None:
            fail("Prefill dispatch failed")


@app.post("/v1/metaserver")
async def metaserver(request: Request):
    params = await request.json()
    request_id = params.get("request_id")
    generation = params.get("kvaf_generation")
    observer = request_observer()
    token = None
    async with proxy_state.metaserver_lock:
        record = proxy_state.req_data_dict.get(request_id)
        if record is None:
            logger.warning("Late metaserver callback request=%s generation=%s", request_id, generation)
            raise HTTPException(status_code=404, detail=f"Unknown metaserver request_id: {request_id!r}")

        req_data, request_length, api, parent = record
        members = proxy_state.metaserver_params[parent]
        previous = members.get(request_id)
        # Each D attempt has its own parent. Pin the first generation AND
        # destination per child, including while its siblings are arriving.
        if (
            previous is not None
            and ("kvaf_generation" in previous or "kvaf_generation" in params)
            and previous != params
        ):
            logger.error(
                "Conflicting KV destination request=%s previous_generation=%s generation=%s endpoint=%s:%s",
                request_id,
                previous.get("kvaf_generation"),
                generation,
                params.get("remote_host"),
                params.get("remote_port"),
            )
            fail = proxy_state.waiting_for_decode.get(parent)
            if fail is not None:
                fail("Conflicting KV allocation before Decode")
            raise HTTPException(status_code=409, detail="Conflicting KV allocation for the same Decode attempt")
        members[request_id] = params
        expected = proxy_state.metaserver_expected_ids[parent]
        ready = proxy_state.metaserver_ready_events[parent]
        task = proxy_state.metaserver_dispatch_tasks.get(parent)
        if observer is not None:
            notify(observer, "generation", parent=parent, request=request_id, generation=generation)
            token = notify(observer, "begin", name="Proxy.metaserver_gather", parent=parent, request=request_id)

        # A failed KVAF POST may have reached P. Keep its failure for
        # idempotent callbacks instead of issuing a second WRITE to D.
        if not generation and task is not None and task.done() and (task.cancelled() or task.exception() is not None):
            task = None
        if task is None and all(child in members for child in expected):
            task = asyncio.create_task(
                dispatch_prefill_batch(req_data, request_length, api, parent, expected, copy.deepcopy(members))
            )
            if generation:
                task.add_done_callback(functools.partial(_prefill_finished, parent))
            proxy_state.metaserver_dispatch_tasks[parent] = task
            ready.set()
            if observer is not None:
                notify(observer, "point", name="PROXY_PREFILL_TASK_QUEUED", parent=parent)

    try:
        if task is None:
            await ready.wait()
            async with proxy_state.metaserver_lock:
                task = proxy_state.metaserver_dispatch_tasks.get(parent)
                if task is None:
                    raise HTTPException(status_code=410, detail="Decode attempt closed before Prefill dispatch")
    finally:
        if observer is not None:
            notify(observer, "end", token=token, success=task is not None)
    try:
        await asyncio.shield(task)
    except Exception as error:
        logger.exception("Prefill failed parent=%s request=%s generation=%s", parent, request_id, generation)
        raise HTTPException(status_code=502, detail="Prefill dispatch failed") from error
    return {"status": "ok"}


if __name__ == "__main__":
    global global_args
    global_args = parse_args()
    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
