import contextlib
import hashlib
import hmac
import json
import logging
import socket
import sys
import threading
import time

import paramiko


class HostKeyMismatch(Exception):
    pass


class PinnedHostKey(paramiko.MissingHostKeyPolicy):
    def __init__(self, fingerprint):
        self.expected = bytes.fromhex(fingerprint)
        if len(self.expected) != 32:
            raise ValueError("Invalid SHA-256 fingerprint length")

    def missing_host_key(self, client, hostname, key):
        actual = hashlib.sha256(key.asbytes()).digest()
        if not hmac.compare_digest(self.expected, actual):
            raise HostKeyMismatch()


def shutdown(sock, how):
    with contextlib.suppress(OSError):
        sock.shutdown(how)


def bridge(local, peer, transport, remote_port):
    with local:
        try:
            channel = transport.open_channel(
                "direct-tcpip", ("127.0.0.1", remote_port), peer, timeout=15
            )
        except (OSError, EOFError, paramiko.SSHException):
            return

        with channel:
            def upload():
                try:
                    while True:
                        data = local.recv(65536)
                        if not data:
                            channel.shutdown_write()
                            return
                        channel.sendall(data)
                except (OSError, EOFError, paramiko.SSHException):
                    channel.close()

            sender = threading.Thread(target=upload, daemon=True)
            sender.start()
            try:
                while True:
                    data = channel.recv(65536)
                    if not data:
                        break
                    local.sendall(data)
                shutdown(local, socket.SHUT_WR)
                while sender.is_alive() and transport.is_active() and not channel.closed:
                    sender.join(1)
            except (OSError, EOFError, paramiko.SSHException):
                pass
            finally:
                shutdown(local, socket.SHUT_RDWR)


def serve(config):
    pin = PinnedHostKey(config["host_key_sha256"])
    delay = 1
    with socket.socket() as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", int(config["local_port"])))
        listener.listen(64)
        listener.settimeout(1)
        remote_port = int(config["remote_port"])
        while True:
            try:
                with paramiko.SSHClient() as client:
                    client.set_missing_host_key_policy(pin)
                    client.connect(
                        config["hostname"], port=int(config["port"]),
                        username=config["username"], password=config["password"],
                        allow_agent=False, look_for_keys=False,
                        timeout=10, banner_timeout=15, auth_timeout=15,
                    )
                    transport = client.get_transport()
                    transport.set_keepalive(15)
                    transport.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    if hasattr(socket, "SIO_KEEPALIVE_VALS"):
                        transport.sock.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 30000, 5000))
                    delay = 1
                    while transport.is_active():
                        try:
                            local, peer = listener.accept()
                        except socket.timeout:
                            continue
                        threading.Thread(
                            target=bridge,
                            args=(local, peer, transport, remote_port),
                            daemon=True,
                        ).start()
            except (HostKeyMismatch, paramiko.BadHostKeyException, paramiko.AuthenticationException):
                return 2
            except (OSError, EOFError, paramiko.SSHException):
                pass
            time.sleep(delay)
            delay = min(delay * 2, 10)


if __name__ == "__main__":
    logging.getLogger("paramiko").addHandler(logging.NullHandler())
    logging.getLogger("paramiko").propagate = False
    try:
        result = serve(json.loads(sys.stdin.readline()))
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        result = 1
    sys.exit(result)
