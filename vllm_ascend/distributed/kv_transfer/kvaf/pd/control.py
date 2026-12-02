# SPDX-License-Identifier: Apache-2.0
"""Bounded TCP control RPC for trusted P/D peers; KV bytes travel via KVAF."""

import importlib
import io
import pickle
import socket
import socketserver
import struct
from contextlib import suppress
from threading import Lock, Thread
from types import SimpleNamespace

from .config import DEFAULT_CONTROL_BACKLOG, validate_control_backlog
from .layout import LayerLayout, Plane
from .registration import SourceMetadata

MAX_MESSAGE_BYTES = 16 * 1024 * 1024
HEADER = struct.Struct("!I")
CONTROL_REUSE_V1 = "control_connection_reuse_v1"
CONTROL_CONNECTIONS_PER_PEER = 4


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


def _read(connection, size):
    parts = bytearray()
    while len(parts) < size:
        data = connection.recv(size - len(parts))
        if not data:
            raise ConnectionError("PD control connection closed before completion")
        parts.extend(data)
    return parts


def _receive(connection):
    size = HEADER.unpack(_read(connection, HEADER.size))[0]
    if not 0 < size <= MAX_MESSAGE_BYTES:
        raise ValueError("invalid PD control message length")
    # SDK Ready/descriptor types implement pickle. Listen only on the trusted
    # deployment network, just like the SDK's own source-control listeners.
    return _MetadataUnpickler(io.BytesIO(_read(connection, size))).load()


def _send(connection, value):
    data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError("PD metadata exceeds the control message limit")
    connection.sendall(HEADER.pack(len(data)) + data)


def _connect(endpoint, timeout):
    host, _, port = endpoint.rpartition(":")
    return socket.create_connection((host, int(port)), timeout=timeout)


def _exchange(connection, message):
    _send(connection, message)
    success, result = _receive(connection)
    if not success:
        raise RuntimeError(f"PD peer rejected operation: {result}")
    return result


def call(endpoint, message, *, timeout=120.0):
    with _connect(endpoint, timeout) as connection:
        return _exchange(connection, message)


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
        self._closed = False
        self._lock = Lock()

    def call(self, message, *, timeout=120.0):
        with self._lock:
            if self._closed:
                raise RuntimeError("PD control connection pool is closed")
            pooled = self._leased < CONTROL_CONNECTIONS_PER_PEER
            if pooled:
                self._leased += 1
                connection = self._idle.pop() if self._idle else None
        if not pooled:
            # Preserve concurrency if all pooled sockets are busy.
            return call(self.endpoint, message, timeout=timeout)

        reusable = False
        try:
            if connection is not None and not _idle_connection_is_open(connection):
                connection.close()
                connection = None
            if connection is None:
                connection = _connect(self.endpoint, timeout)
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                message = dict(message, **{CONTROL_REUSE_V1: True})
            connection.settimeout(timeout)
            # Once the RPC starts, a lost reply is handled by the caller's
            # original operation-specific recovery, never by resending here.
            result = _exchange(connection, message)
            reusable = True
            return result
        finally:
            with self._lock:
                self._leased -= 1
                if reusable and not self._closed:
                    self._idle.append(connection)
                    connection = None
            if connection is not None:
                connection.close()

    def close(self):
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
        for connection in idle:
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
                try:
                    while True:
                        try:
                            message = _receive(connection)
                        except OSError:
                            return  # EOF, a failed read, or the idle timeout.
                        except Exception as exc:
                            _send(connection, (False, f"{type(exc).__name__}: {exc}"))
                            return  # Framing may no longer be aligned.
                        if (
                            not persistent
                            and isinstance(message, dict)
                            and message.pop(CONTROL_REUSE_V1, False) is True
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
                        _send(connection, result)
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
