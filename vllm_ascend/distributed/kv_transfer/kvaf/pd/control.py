# SPDX-License-Identifier: Apache-2.0
"""Bounded TCP control RPC for trusted P/D peers; KV bytes travel via KVAF."""

import importlib
import io
import logging
import pickle
import socket
import socketserver
import struct
from contextlib import suppress
from itertools import count
from threading import Condition, Lock, Thread
from time import monotonic
from types import SimpleNamespace

from .config import DEFAULT_CONTROL_BACKLOG, validate_control_backlog
from .layout import LayerLayout, Plane
from .registration import SourceMetadata

MAX_MESSAGE_BYTES = 16 * 1024 * 1024
HEADER = struct.Struct("!I")
CONTROL_REUSE_V1 = "control_connection_reuse_v1"
CONTROL_REUSE_V2 = "control_connection_reuse_v2"
CONTROL_CONNECTIONS_PER_PEER = 4
_V2_MAGIC = b"KVP2"
_V2_HEADER = struct.Struct("!QI")
_PROGRESS_OPERATIONS = frozenset(("complete", "status", "cancel", "push_result", "ack_complete"))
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


def _read(connection, size, *, phase, deadline=None):
    parts = bytearray()
    while len(parts) < size:
        try:
            if deadline is not None:
                connection.settimeout(_remaining(deadline))
            data = connection.recv(size - len(parts))
            if not data:
                raise ConnectionError("PD control connection closed before completion")
        except OSError as exc:
            exc.add_note(f"PD control read: phase={phase} expected_bytes={size} received_bytes={len(parts)}")
            raise
        parts.extend(data)
    return parts


def _receive(connection):
    return _receive_payload(connection, HEADER.unpack(_read(connection, HEADER.size, phase="header"))[0])


def _receive_payload(connection, size, *, deadline=None):
    if not 0 < size <= MAX_MESSAGE_BYTES:
        raise ValueError(f"invalid PD control message length: declared_bytes={size}")
    # SDK Ready/descriptor types implement pickle. Listen only on the trusted
    # deployment network, just like the SDK's own source-control listeners.
    payload = _read(connection, size, phase="payload", deadline=deadline)
    try:
        return _MetadataUnpickler(io.BytesIO(payload)).load()
    except pickle.UnpicklingError as exc:
        exc.add_note(f"PD control frame: declared_bytes={size} first_byte=0x{payload[0]:02x}")
        raise


def _send(connection, value, *, rpc_id=None, deadline=None):
    data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError("PD metadata exceeds the control message limit")
    header = HEADER.pack(len(data)) if rpc_id is None else _V2_MAGIC + _V2_HEADER.pack(rpc_id, len(data))
    try:
        if deadline is not None:
            connection.settimeout(_remaining(deadline))
        connection.sendall(header + data)
    except OSError as exc:
        exc.add_note(f"PD control send: payload_bytes={len(data)}")
        raise
    return len(data)


def _connect(endpoint, timeout):
    host, _, port = endpoint.rpartition(":")
    return socket.create_connection((host, int(port)), timeout=timeout)


def _exchange(connection, message, *, endpoint, socket_mode, pool_leased=None, rpc_id=None, deadline=None):
    _send(connection, message, rpc_id=rpc_id, deadline=deadline)
    try:
        if rpc_id is None:
            response = _receive(connection)
        else:
            if _read(connection, len(_V2_MAGIC), phase="magic", deadline=deadline) != _V2_MAGIC:
                raise ControlFrameError("PD control reply has incorrect frame magic")
            reply_id, size = _V2_HEADER.unpack(_read(connection, _V2_HEADER.size, phase="header", deadline=deadline))
            if reply_id != rpc_id:
                raise ControlFrameError(f"PD control reply identity mismatch: expected={rpc_id} received={reply_id}")
            response = _receive_payload(connection, size, deadline=deadline)
        if type(response) is not tuple or len(response) != 2 or type(response[0]) is not bool:
            raise ControlFrameError("invalid PD control response envelope")
        if rpc_id is not None and response[0] and message.get("op") == "plan" and "job" in message:
            result = response[1]
            if type(result) is not dict or result.get("job") != message["job"]:
                raise ControlFrameError("PD control plan reply does not confirm the original job")
    except (pickle.UnpicklingError, EOFError, OSError, ValueError) as exc:
        local = None
        with suppress(OSError):
            local = connection.getsockname()
        logger.exception(
            "KVAF PD control response %s failed: endpoint=%s local=%s op=%s request=%s generation=%s "
            "job=%s layer=%s rpc_id=%s socket_mode=%s pool_leased_at_checkout=%s pool_limit=%s",
            "decode" if isinstance(exc, pickle.UnpicklingError) else "read",
            endpoint,
            local,
            message.get("op"),
            message.get("request"),
            message.get("generation"),
            message.get("job"),
            message.get("layer"),
            rpc_id,
            socket_mode,
            pool_leased,
            CONTROL_CONNECTIONS_PER_PEER,
        )
        if rpc_id is not None and isinstance(exc, (pickle.UnpicklingError, EOFError, ValueError)):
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
        connection.recv(1, socket.MSG_PEEK)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


class ControlConnectionPool:
    """Bounded persistent sockets for a single D peer, one RPC per socket."""

    def __init__(self, endpoint):
        self.endpoint = endpoint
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
        connection, leased = self._checkout(deadline, limit)
        while connection is not None and not _idle_connection_is_open(connection):
            self._release(connection)
            connection, leased = self._checkout(deadline, limit)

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

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                connection = self.request
                connection.settimeout(timeout)
                persistent = False
                v2 = None
                try:
                    while True:
                        try:
                            prefix = _read(connection, HEADER.size, phase="header")
                            framed = prefix == _V2_MAGIC
                            if v2 is not None and v2 != framed:
                                return
                            v2 = framed
                            rpc_id = None
                            if v2:
                                rpc_id, size = _V2_HEADER.unpack(_read(connection, _V2_HEADER.size, phase="header"))
                            else:
                                size = HEADER.unpack(prefix)[0]
                            message = _receive_payload(connection, size)
                        except OSError:
                            return  # EOF, a failed read, or the idle timeout.
                        except Exception as exc:
                            if not v2:
                                _send(connection, (False, f"{type(exc).__name__}: {exc}"))
                            return  # Framing may no longer be aligned.
                        if not persistent and (
                            v2 or (isinstance(message, dict) and message.pop(CONTROL_REUSE_V1, False) is True)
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
                        # A lost ACK never permits the caller to reuse its source.
                        if isinstance(message, dict) and message.get("op") == "plan" and message.get("job"):
                            try:
                                size = _send(connection, result, rpc_id=rpc_id)
                            except (OSError, ValueError, pickle.PicklingError):
                                logger.exception(
                                    "KVAF PD control plan reply failed: peer=%s job=%s generation=%s "
                                    "persistent=%s rpc_id=%s",
                                    self.client_address,
                                    message["job"],
                                    message.get("generation"),
                                    persistent,
                                    rpc_id,
                                )
                                raise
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
                        else:
                            _send(connection, result, rpc_id=rpc_id)
                        if not persistent:
                            return
                except OSError:
                    pass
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
