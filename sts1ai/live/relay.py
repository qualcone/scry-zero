r"""Communication Mod <-> TCP relay (Windows port of latioswang/sts research/realgame/commrelay.py, MIT).

This is the process the game launches (CommunicationMod config `command=`). It stays trivial so the AI client can be
started, stopped and restarted without restarting the game:

    game --stdin/stdout-- relay.py --TCP 127.0.0.1:8765-- sts1ai.live.play (sts_env.live_run)

One message per line in each direction. The latest state line is replayed to a client when it connects. Every line
both ways goes to runs/live/transcript-<time>.jsonl, so with no client attached it simply records a human playing.

CommunicationMod config line:
command=D\:\\Projects\\sts1-ai\\.venv\\Scripts\\python.exe D\:\\Projects\\sts1-ai\\sts1ai\\live\\relay.py
"""
import json
import os
import socket
import sys
import threading
import time

PORT = int(os.environ.get("STS1AI_RELAY_PORT", "8765"))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def decode(raw):
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", "replace")


class Relay:
    def __init__(self):
        self.lock = threading.Lock()
        self.client = None
        self.last_state = None
        d = os.path.join(ROOT, "runs", "live")
        os.makedirs(d, exist_ok=True)
        self.log = open(os.path.join(d, time.strftime("transcript-%Y%m%d-%H%M%S.jsonl")), "a", encoding="utf-8",
                        buffering=1)

    def record(self, direction, line):
        self.log.write(json.dumps({"t": round(time.time(), 3), "dir": direction, "line": line}, ensure_ascii=False) + "\n")

    def send_to_client(self, line):
        if self.client is None:
            return
        try:
            self.client.sendall(line.encode("utf-8") + b"\n")
        except OSError:
            self.drop_client()

    def drop_client(self):
        try:
            self.client.close()
        except OSError:
            pass
        self.client = None

    def pump_game(self):
        """Game -> client. Ends the relay when the game closes our stdin."""
        for raw in sys.stdin.buffer:
            line = decode(raw).rstrip("\r\n")
            self.record("game", line)
            with self.lock:
                self.last_state = line
                self.send_to_client(line)
        os._exit(0)

    def serve_client(self, conn):
        """Client -> game, until the client disconnects."""
        buf = conn.makefile("r", encoding="utf-8", newline="\n")
        try:
            for raw in buf:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                if line.startswith("#"):          # transcript note, never sent to the game
                    self.record("note", line[1:])
                    continue
                self.record("client", line)
                sys.stdout.buffer.write(line.encode("utf-8") + b"\n")
                sys.stdout.flush()
        except OSError:
            pass
        with self.lock:
            if self.client is conn:
                self.drop_client()

    def serve(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_REUSEADDR"):
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # a quick game restart can leave the old relay's connections in TIME_WAIT: retry the bind for a few seconds
        deadline = time.time() + 20.0
        while True:
            try:
                srv.bind(("127.0.0.1", PORT))
                break
            except OSError as e:
                if time.time() >= deadline:
                    raise
                time.sleep(0.5)
        srv.listen(1)
        while True:
            conn, _ = srv.accept()
            with self.lock:
                if self.client is not None:
                    self.drop_client()
                self.client = conn
                self.record("note", "client connected")
                if self.last_state is not None:
                    self.send_to_client(self.last_state)
            threading.Thread(target=self.serve_client, args=(conn,), daemon=True).start()


def main():
    relay = Relay()
    threading.Thread(target=relay.serve, daemon=True).start()
    sys.stdout.buffer.write(b"ready\n")
    sys.stdout.flush()
    relay.pump_game()


if __name__ == "__main__":
    main()
