"""Bounded file snapshots and Unix HTTP transport, without simulation code."""
import http.client
import json
import os
from pathlib import Path
import socket
import stat

MAX_BYTES = 131072
SOCKET = '/run/design-evaluator/evaluator.sock'


def read_regular_file(path, limit=MAX_BYTES):
    parts = Path(path).absolute().parts
    directory = os.open(parts[0], os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    descriptor = None
    try:
        for part in parts[1:-1]:
            if part in {'.', '..'}:
                raise ValueError('Parent traversal is not accepted')
            following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = following
        descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or not 1 <= before.st_size <= limit:
            raise ValueError('Expected a bounded nonempty regular file')
        payload = bytearray()
        while len(payload) <= limit:
            block = os.read(descriptor, min(65536, limit + 1 - len(payload)))
            if not block:
                break
            payload.extend(block)
        after = os.fstat(descriptor)
        if len(payload) > limit or (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('File changed while collecting')
        return bytes(payload)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(directory)


class Connection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__('localhost', timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def query(endpoint, payload=None, socket_path=SOCKET):
    client = Connection(socket_path, 1200)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        client.request('POST' if body is not None else 'GET', endpoint, body,
                       {'Content-Type': 'application/json'})
        response = client.getresponse()
        data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError('Oversized response')
        return json.loads(data)
    finally:
        client.close()
