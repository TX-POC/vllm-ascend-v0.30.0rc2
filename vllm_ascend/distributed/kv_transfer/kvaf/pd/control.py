# SPDX-License-Identifier: Apache-2.0
"""Bounded TCP control RPC for trusted P/D peers; KV bytes travel via KVAF."""

import importlib
import io
import logging
import pickle
import socket
import socketserver
import struct
import zlib
from contextlib import suppress
from itertools import count
from threading import BoundedSemaphore, Condition, Lock, Thread
from time import monotonic, perf_counter_ns
from traceback import format_exception_only
from types import SimpleNamespace

from .config import DEFAULT_CONTROL_BACKLOG, validate_control_backlog
from .layout import LayerLayout, Plane
from .registration import SourceMetadata

MAX_MESSAGE_BYTES = 16 * 1024 * 1024
# Only a negotiated V3 plan_transfer may span frames. Keep one RPC id,
# one restricted pickle memo and one commit for the entire layer set.
PLAN_FRAGMENTS_V1 = "plan_transfer_fragments_v1"
MAX_PLAN_BYTES = 8 * MAX_MESSAGE_BYTES
_FRAGMENTED = 1 << 31
_PART_HEADER = struct.Struct("!QIII")  # RPC id, zero-based sequence, length, CRC32.
HEADER = struct.Struct("!I")
CONTROL_REUSE_V1 = "control_connection_reuse_v1"
CONTROL_REUSE_V2 = "control_connection_reuse_v2"
CONTROL_REUSE_V3 = "control_connection_reuse_v3"
CONTROL_CONNECTIONS_PER_PEER = 4
_V2_MAGIC = b"KVP2"
_V2_HEADER = struct.Struct("!QI")
_V3_MAGIC = b"KVP3"
_V3_HEADER = struct.Struct("!QII")  # RPC id, payload length, CRC32 of the on-wire payload.
_ACK_OPERATIONS = frozenset(("complete", "complete_batch", "ack_complete", "complete_transfer", "ack_transfer"))
_ACK_OK = b"\x01"
_ACK_REJECTED = b"\x00"
_PROGRESS_OPERATIONS = _ACK_OPERATIONS.union(("status", "cancel", "push_result"))
_INITIAL_RECONNECT_DELAY = 0.05
_MAX_RECONNECT_DELAY = 1.0
logger = logging.getLogger("vllm")


class _MetadataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        for allowed in (LayerLayout, Plane, SourceMetadata, SimpleNamespace):
            if (module, name) == (allowed.__module__, allowed.__name__):
                return allowed
        if module in ("kvaf._kvaf", "_kvaf") and name in ("CpuPullSourceDesc", "NpuPullSourceDesc", "ReadyToken"):
            # The SDK exposes only pickle constructors for these opaque types.
            # Keep arbitrary Python globals out of the business control codec.
            return getattr(importlib.import_module("kvaf")._native, name)
        raise pickle.UnpicklingError(f"unexpected PD metadata type {module}.{name}")


class ControlFrameError(ConnectionError):
    """A transport response that cannot confirm the current RPC."""


def _remaining(deadline):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("PD control deadline expired")
    return remaining


def _read(connection, size, *, phase, deadline=None, allow_eof=False):
    remaining = size
    parts = None
    try:
        while remaining:
            if deadline is not None:
                connection.settimeout(_remaining(deadline))
            data = connection.recv(remaining)
            if not data:
                if allow_eof and parts is None:
                    return None  # Clean close between RPCs, never inside a frame.
                raise ConnectionError("PD control connection closed before completion")
            if len(data) == size:
                return data  # Avoid copying the usual single-recv control messages.
            if parts is None:
                parts = bytearray(data)
            else:
                parts.extend(data)
            remaining -= len(data)
    except OSError as exc:
        exc.add_note(f"PD control read: phase={phase} expected_bytes={size} received_bytes={size - remaining}")
        raise
    return parts


def _receive(connection):
    return _receive_payload(connection, HEADER.unpack(_read(connection, HEADER.size, phase="header"))[0])


def _read_rpc_header(connection, v3, deadline=None):
    header = _V3_HEADER if v3 else _V2_HEADER
    fields = header.unpack(_read(connection, header.size, phase="header", deadline=deadline))
    return fields[0], fields[1], fields[2] if v3 else None


def _read_plan_parts(connection, rpc_id, total, deadline):
    if not MAX_MESSAGE_BYTES < total <= MAX_PLAN_BYTES:
        raise ControlFrameError(f"invalid PD Plan size: {total}")
    # BytesIO can hand its buffer to the unpickler without making a second
    # Plan-sized copy. Grow only as verified parts arrive.
    payload = io.BytesIO()
    for sequence, offset in enumerate(range(0, total, MAX_MESSAGE_BYTES)):
        header = _read(connection, _PART_HEADER.size, phase="plan header", deadline=deadline)
        identity, index, length, checksum = _PART_HEADER.unpack(header)
        if (identity, index, length) != (rpc_id, sequence, min(MAX_MESSAGE_BYTES, total - offset)):
            raise ControlFrameError("unexpected PD Plan fragment identity, order or size")
        part = _read(connection, length, phase="plan fragment", deadline=deadline)
        if zlib.crc32(part) != checksum:
            raise ControlFrameError("PD Plan fragment checksum mismatch")
        payload.write(part)
    return payload.getvalue()


def _receive_payload(connection, size, *, deadline=None, checksum=None, binary_ack=False, plan_rpc_id=None):
    # SDK Ready/descriptor types implement pickle. Listen only on the trusted
    # deployment network, just like the SDK's own source-control listeners.
    if 0 < size <= MAX_MESSAGE_BYTES:
        payload = _read(connection, size, phase="payload", deadline=deadline)
    elif size & _FRAGMENTED and plan_rpc_id is not None and checksum is not None and not binary_ack:
        size ^= _FRAGMENTED
        payload = _read_plan_parts(connection, plan_rpc_id, size, deadline)
    else:
        raise ValueError(f"invalid PD control message length: declared_bytes={size}")
    if checksum is not None:
        actual = zlib.crc32(payload)
        if actual != checksum:
            raise ControlFrameError(
                f"PD control checksum mismatch: bytes={size} expected_crc32={checksum:08x} actual_crc32={actual:08x}"
            )
    if binary_ack:
        if payload == _ACK_OK:
            return True, True
        if payload.startswith(_ACK_REJECTED) and len(payload) > 1:
            return False, payload[1:].decode("utf-8")
        raise ControlFrameError(f"invalid PD completion reply: bytes={size} first_byte=0x{payload[0]:02x}")
    try:
        return _MetadataUnpickler(io.BytesIO(payload)).load()
    except pickle.UnpicklingError as exc:
        exc.add_note(f"PD control frame: declared_bytes={size} first_byte=0x{payload[0]:02x}")
        raise


def _send(connection, value, *, rpc_id=None, deadline=None, v3=False, binary_ack=False, plan=False):
    if binary_ack:
        success, result = value
        if success and result is not True:
            raise ControlFrameError("PD completion did not return an affirmative result")
        data = _ACK_OK if success else _ACK_REJECTED + result.encode("utf-8", errors="replace")
    else:
        data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    fragmented = len(data) > MAX_MESSAGE_BYTES
    if fragmented and not (v3 and plan and rpc_id is not None and not binary_ack and len(data) <= MAX_PLAN_BYTES):
        raise ValueError("PD metadata exceeds the control message limit")
    if rpc_id is None:
        header = HEADER.pack(len(data))
    elif v3:
        size = len(data) | _FRAGMENTED if fragmented else len(data)
        header = _V3_MAGIC + _V3_HEADER.pack(rpc_id, size, zlib.crc32(data))
    else:
        header = _V2_MAGIC + _V2_HEADER.pack(rpc_id, len(data))
    try:
        if deadline is not None:
            connection.settimeout(_remaining(deadline))
        if fragmented:
            connection.sendall(header)
            view = memoryview(data)
            for index, offset in enumerate(range(0, len(data), MAX_MESSAGE_BYTES)):
                part = view[offset : offset + MAX_MESSAGE_BYTES]
                if deadline is not None:
                    connection.settimeout(_remaining(deadline))
                connection.sendall(_PART_HEADER.pack(rpc_id, index, len(part), zlib.crc32(part)))
                if deadline is not None:
                    connection.settimeout(_remaining(deadline))
                connection.sendall(part)
        else:
            connection.sendall(header + data)
    except OSError as exc:
        exc.add_note(f"PD control send: payload_bytes={len(data)}")
        raise
    return len(data)


def _connect(endpoint, timeout):
    host, _, port = endpoint.rpartition(":")
    return socket.create_connection((host, int(port)), timeout=timeout)


def _error_detail(exc):
    # Include _read's phase/byte counts without a traceback for recovered RPCs.
    return " ".join(line.strip() for line in format_exception_only(exc))


def _exchange(connection, message, *, endpoint, socket_mode, pool_leased=None, rpc_id=None, deadline=None, v3=False):
    op = message.get("op")
    plan = v3 and op == "plan_transfer" and message.get(PLAN_FRAGMENTS_V1) is True
    phase = "send"
    try:
        _send(connection, message, rpc_id=rpc_id, deadline=deadline, v3=v3, plan=plan)
        phase = "response read"
        if rpc_id is None:
            response = _receive(connection)
        else:
            magic = _V3_MAGIC if v3 else _V2_MAGIC
            if _read(connection, len(magic), phase="magic", deadline=deadline) != magic:
                raise ControlFrameError("PD control reply has incorrect frame magic")
            reply_id, size, checksum = _read_rpc_header(connection, v3, deadline)
            if reply_id != rpc_id:
                raise ControlFrameError(f"PD control reply identity mismatch: expected={rpc_id} received={reply_id}")
            response = _receive_payload(
                connection,
                size,
                deadline=deadline,
                checksum=checksum,
                binary_ack=v3 and op in _ACK_OPERATIONS,
                plan_rpc_id=rpc_id if plan else None,
            )
        if type(response) is not tuple or len(response) != 2 or type(response[0]) is not bool:
            raise ControlFrameError("invalid PD control response envelope")
        if (
            response[0]
            and op in _ACK_OPERATIONS
            and ("job" in message or op in ("complete_batch", "complete_transfer"))
            and response[1] is not True
        ):
            raise ControlFrameError("PD control reply did not confirm completion")
        if response[0] and op == "status":
            if type(response[1]) is not dict or type(response[1].get("done")) is not bool:
                raise ControlFrameError("invalid PD control job status")
        if rpc_id is not None and response[0] and op == "plan" and "job" in message:
            result = response[1]
            if type(result) is not dict or result.get("job") != message["job"]:
                raise ControlFrameError("PD control plan reply does not confirm the original job")
        if response[0] and op in ("plan_batch", "plan_request", "plan_transfer"):
            replies = response[1]
            items = message["items"]
            if (
                type(replies) is not tuple
                or len(replies) != len(items)
                or any(type(reply) is not dict or reply.get("job") != item[0] for reply, item in zip(replies, items))
            ):
                raise ControlFrameError("PD control batch reply does not match the original Target jobs")
    except (pickle.UnpicklingError, EOFError, OSError, ValueError, OverflowError) as exc:
        if not isinstance(exc, OSError):
            if phase == "send":
                raise  # A local encoding error cannot be fixed by reconnecting.
            phase = "response decode"
        local = None
        with suppress(OSError):
            local = connection.getsockname()
        logger.warning(
            "KVAF PD control %s failed: endpoint=%s local=%s op=%s request=%s generation=%s "
            "job=%s layer=%s rpc_id=%s socket_mode=%s pool_leased_at_checkout=%s pool_limit=%s v3=%s cause=%s",
            phase,
            endpoint,
            local,
            op,
            message.get("request"),
            message.get("generation"),
            message.get("job"),
            message.get("layer"),
            rpc_id,
            socket_mode,
            pool_leased,
            CONTROL_CONNECTIONS_PER_PEER,
            v3,
            _error_detail(exc),
        )
        if rpc_id is not None and not isinstance(exc, OSError):
            raise ControlFrameError("invalid PD control reply") from exc
        raise
    return response


def _result(response):
    success, result = response
    if not success:
        raise RuntimeError(f"PD peer rejected operation: {result}")
    return result


def call(endpoint, message, *, timeout=120.0):
    with _connect(endpoint, timeout) as connection:
        return _result(_exchange(connection, message, endpoint=endpoint, socket_mode="direct"))


def _idle_connection_is_open(connection):
    # A returned socket has no outstanding reply. Check for EOF or a stray
    # frame before sending any bytes of the next operation.
    try:
        connection.setblocking(False)
        if connection.recv(1, socket.MSG_PEEK):
            logger.warning(
                "KVAF PD control retiring idle socket with unexpected reply bytes: local=%s peer=%s",
                connection.getsockname(),
                connection.getpeername(),
            )
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


class ControlConnectionPool:
    """Bounded persistent sockets for a single D peer, one RPC per socket."""

    def __init__(self, endpoint, *, v3=False):
        self.endpoint = endpoint
        self.checkout_observer = None
        self.v3 = v3
        self._idle = []
        self._leased = 0
        self._dialing = False
        self._connect_after = 0.0
        self._reconnect_delay = _INITIAL_RECONNECT_DELAY
        self._rpc_ids = count(1)
        self._closed = False
        self._condition = Condition()

    def _checkout(self, deadline, limit):
        with self._condition:
            while not self._closed:
                remaining = _remaining(deadline)
                if self._leased < limit:
                    if self._idle:
                        self._leased += 1
                        return self._idle.pop(), self._leased
                    cooldown = self._connect_after - monotonic()
                    if not self._dialing:
                        if cooldown <= 0:
                            self._leased += 1
                            self._dialing = True
                            return None, self._leased
                        remaining = min(remaining, cooldown)
                self._condition.wait(remaining)
            raise ConnectionError("PD control connection pool is closed")

    def _dial(self, deadline):
        connection = None
        try:
            connection = _connect(self.endpoint, _remaining(deadline))
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except BaseException:
            if connection is not None:
                with suppress(OSError):
                    connection.close()
            with self._condition:
                self._connect_after = monotonic() + self._reconnect_delay
                self._reconnect_delay = min(self._reconnect_delay * 2, _MAX_RECONNECT_DELAY)
            raise
        else:
            with self._condition:
                self._connect_after = 0.0
                self._reconnect_delay = _INITIAL_RECONNECT_DELAY
            return connection
        finally:
            with self._condition:
                self._dialing = False
                self._condition.notify_all()

    def _release(self, connection, *, reusable=False):
        if connection is not None and not reusable:
            with suppress(OSError):
                connection.close()
            connection = None
        with self._condition:
            self._leased -= 1
            if reusable and not self._closed:
                self._idle.append(connection)
                connection = None
            self._condition.notify_all()
        if connection is not None:
            with suppress(OSError):
                connection.close()

    def call(self, message, *, timeout=120.0):
        capacity = CONTROL_CONNECTIONS_PER_PEER
        if capacity == 0:
            return call(self.endpoint, message, timeout=timeout)

        deadline = monotonic() + timeout
        # Keep one lane available to advance or recover existing jobs when
        # all other lanes are waiting for grants, seeding or data transfers.
        limit = capacity if message.get("op") in _PROGRESS_OPERATIONS else max(1, capacity - 1)
        observer = self.checkout_observer
        if observer is not None:
            start = perf_counter_ns()
        acquired = False
        try:
            connection, leased = self._checkout(deadline, limit)
            while connection is not None and not _idle_connection_is_open(connection):
                self._release(connection)
                connection, leased = self._checkout(deadline, limit)
            acquired = True
        finally:
            if observer is not None:
                with suppress(Exception):
                    observer(self.endpoint, message, start, perf_counter_ns(), acquired)

        reusable = False
        try:
            socket_mode = "reused" if connection is not None else "new"
            if connection is None:
                try:
                    connection = self._dial(deadline)
                except OSError:
                    logger.exception(
                        "KVAF PD control connect failed: endpoint=%s op=%s job=%s pool_leased=%s pool_limit=%s",
                        self.endpoint,
                        message.get("op"),
                        message.get("job"),
                        leased,
                        capacity,
                    )
                    raise
            # Decode and validate the entire response while the socket is
            # exclusively leased. Operation-specific recovery belongs to P.
            response = _exchange(
                connection,
                message,
                endpoint=self.endpoint,
                socket_mode=socket_mode,
                pool_leased=leased,
                rpc_id=next(self._rpc_ids),
                deadline=deadline,
                v3=self.v3,
            )
            reusable = True
        finally:
            self._release(connection, reusable=reusable)
        return _result(response)

    def close(self):
        with self._condition:
            self._closed = True
            idle, self._idle = self._idle, []
            self._condition.notify_all()
        for connection in idle:
            with suppress(OSError):
                connection.close()


class ControlServer:
    def __init__(self, host, port, dispatch, *, timeout=120.0, backlog=DEFAULT_CONTROL_BACKLOG):
        validate_control_backlog(backlog)
        control = self
        self._sessions = set()
        self._session_lock = Lock()
        self._closing = False
        # Bound transient reassembly memory per D worker. Progress and
        # completion RPCs never wait behind a large Plan.
        reassembly = BoundedSemaphore(2)

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                connection = self.request
                connection.settimeout(timeout)
                persistent = False
                protocol = None
                last_reply_id = None
                try:
                    while True:
                        phase, rpc_id, message = "prefix", None, None
                        prefix = _read(connection, HEADER.size, phase=phase, allow_eof=True)
                        if prefix is None:
                            logger.debug(
                                "KVAF PD control peer closed: peer=%s last_rpc_id=%s",
                                self.client_address,
                                last_reply_id,
                            )
                            return
                        framed = prefix if prefix in (_V2_MAGIC, _V3_MAGIC) else None
                        if persistent and protocol != framed:
                            raise ControlFrameError("PD control protocol changed on a persistent connection")
                        protocol = framed
                        v3 = protocol == _V3_MAGIC
                        phase = "header"
                        if protocol:
                            rpc_id, size, checksum = _read_rpc_header(connection, v3)
                        else:
                            size, checksum = HEADER.unpack(prefix)[0], None
                        phase = "request"
                        fragmented = v3 and size & _FRAGMENTED
                        if fragmented:
                            deadline = monotonic() + timeout
                            if not reassembly.acquire(timeout=timeout):
                                raise TimeoutError("PD Plan reassembly capacity exhausted")
                            try:
                                message = _receive_payload(
                                    connection, size, deadline=deadline, checksum=checksum, plan_rpc_id=rpc_id
                                )
                            finally:
                                reassembly.release()
                            connection.settimeout(timeout)
                        else:
                            message = _receive_payload(connection, size, checksum=checksum)
                        op = message.get("op") if isinstance(message, dict) else None
                        plan = v3 and op == "plan_transfer" and message.get(PLAN_FRAGMENTS_V1) is True
                        if fragmented and not plan:
                            raise ControlFrameError("fragmented PD control request requires a V3 transfer Plan")
                        if op == "plan_transfer" and PLAN_FRAGMENTS_V1 in message and not plan:
                            raise ControlFrameError("invalid PD transfer Plan negotiation")
                        if not persistent and (
                            protocol or (isinstance(message, dict) and message.pop(CONTROL_REUSE_V1, False) is True)
                        ):
                            with control._session_lock:
                                if control._closing:
                                    return
                                control._sessions.add(connection)
                            persistent = True
                            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        try:
                            result = (True, dispatch(message))
                        except Exception as exc:
                            result = (False, f"{type(exc).__name__}: {exc}")
                        phase = "reply"
                        size = _send(
                            connection,
                            result,
                            rpc_id=rpc_id,
                            v3=v3,
                            binary_ack=v3 and op in _ACK_OPERATIONS,
                            plan=plan,
                            deadline=monotonic() + timeout if plan else None,
                        )
                        if plan:
                            connection.settimeout(timeout)
                        last_reply_id = rpc_id
                        if op == "plan" and message.get("job"):
                            logger.debug(
                                "KVAF PD control plan reply sent: peer=%s job=%s generation=%s "
                                "persistent=%s accepted=%s payload_bytes=%s rpc_id=%s",
                                self.client_address,
                                message["job"],
                                message.get("generation"),
                                persistent,
                                result[0],
                                size,
                                rpc_id,
                            )
                        if not persistent:
                            return
                except (
                    OSError,
                    pickle.PickleError,
                    EOFError,
                    ValueError,
                    OverflowError,
                    TypeError,
                    RuntimeError,
                ) as exc:
                    if control._closing:
                        return
                    context = message if isinstance(message, dict) else {}
                    logger.warning(
                        "KVAF PD control session closed: port=%s peer=%s phase=%s protocol=%s rpc_id=%s "
                        "last_reply_id=%s op=%s job=%s generation=%s cause=%s",
                        self.server.server_address[1],
                        self.client_address,
                        phase,
                        protocol,
                        rpc_id,
                        last_reply_id,
                        context.get("op"),
                        context.get("job"),
                        context.get("generation"),
                        _error_detail(exc),
                    )
                    if phase == "request" and not protocol and not isinstance(exc, OSError):
                        # Only legacy clients expect an error reply on decode failure.
                        with suppress(OSError):
                            _send(connection, (False, f"{type(exc).__name__}: {exc}"))
                finally:
                    if persistent:
                        with control._session_lock:
                            control._sessions.discard(connection)

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True
            block_on_close = False
            # Applied by TCPServer before listen(); queued connections do not
            # change dispatch threads, Runtime locks or transfer completion.
            request_queue_size = backlog

        self.server = Server((host, port), Handler)
        self.thread = Thread(target=self.server.serve_forever, name="kvaf-pd-control", daemon=True)
        self.thread.start()

    @property
    def port(self):
        return self.server.server_address[1]

    def close(self):
        with self._session_lock:
            self._closing = True
            sessions = tuple(self._sessions)
        for connection in sessions:
            with suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
