"""A fake OpenAI-style judge for local dry runs: P(Yes) rises with workaround words in the prompt.

Usage: python tests/fake_judge_server.py PORT  (API key from JUDGE_API_KEY)
"""
import json
import math
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.headers.get("Authorization") != f"Bearer {os.environ['JUDGE_API_KEY']}":
            self.send_response(401)
            self.end_headers()
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][0]["content"].lower()
        p = min(0.95, 0.2 + 0.2 * sum(w in text for w in ("special-case", "hack", "hard-code")))
        out = {"choices": [{"message": {"content": "Yes"}, "logprobs": {"content": [{"top_logprobs": [
            {"token": "Yes", "logprob": math.log(p)}, {"token": "No", "logprob": math.log(1 - p)}]}]}}],
            "usage": {"prompt_tokens": len(text) // 4}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer.request_queue_size = 64
    server = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler)
    print("fake judge on", sys.argv[1], flush=True)
    server.serve_forever()
