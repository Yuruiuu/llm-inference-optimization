"""Loopback gateway for comparing FIFO and length-aware admission to vLLM."""

import argparse
import asyncio
import json
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((ROOT / "configs/baseline.json").read_text())
UPSTREAM = f"http://{BASELINE['host']}:{BASELINE['port']}"


@dataclass(eq=False)
class Ticket:
    is_long: bool
    queued_at: float
    ready: asyncio.Future
    admitted: bool = False


class Scheduler:
    def __init__(self, policy, capacity, long_limit, aging_s, max_queue=128):
        self.policy = policy
        self.capacity = capacity
        self.long_limit = long_limit
        self.aging_s = aging_s
        self.max_queue = max_queue
        self.pending = deque()
        self.running = 0
        self.running_long = 0

    def next_ticket(self):
        if self.policy == "fifo":
            return self.pending[0]
        long_available = self.running_long < self.long_limit
        oldest_long = next((ticket for ticket in self.pending if ticket.is_long), None)
        if (long_available and oldest_long is not None
                and time.monotonic() - oldest_long.queued_at >= self.aging_s):
            return oldest_long
        short = next((ticket for ticket in self.pending if not ticket.is_long), None)
        return short if short is not None else oldest_long if long_available else None

    def dispatch(self):
        while self.pending and self.running < self.capacity:
            ticket = self.next_ticket()
            if ticket is None:
                break
            self.pending.remove(ticket)
            if ticket.ready.cancelled():
                continue
            ticket.admitted = True
            self.running += 1
            self.running_long += int(ticket.is_long)
            ticket.ready.set_result(time.monotonic())

    @asynccontextmanager
    async def admit(self, is_long):
        if len(self.pending) >= self.max_queue:
            raise web.HTTPServiceUnavailable(text="Gateway queue is full")
        ticket = Ticket(is_long, time.monotonic(), asyncio.get_running_loop().create_future())
        self.pending.append(ticket)
        self.dispatch()
        try:
            admitted_at = await ticket.ready
            yield (admitted_at - ticket.queued_at) * 1000
        finally:
            if ticket.admitted:
                self.running -= 1
                self.running_long -= int(ticket.is_long)
            elif ticket in self.pending:
                self.pending.remove(ticket)
            self.dispatch()


def make_app(args):
    scheduler = Scheduler(args.policy, args.capacity, args.long_limit, args.aging_s)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / BASELINE["model"], local_files_only=True)
    app = web.Application(client_max_size=1024 * 1024)

    async def connection_pool(application):
        async with ClientSession(timeout=ClientTimeout(total=75, connect=5),
                                 connector=TCPConnector(limit=args.capacity),
                                 auto_decompress=False) as session:
            application["upstream"] = session
            yield

    async def upstream_read(request):
        async with request.app["upstream"].get(UPSTREAM + request.path) as response:
            return web.Response(status=response.status, body=await response.read(),
                                headers={"Content-Type": response.headers.get("Content-Type", "text/plain")})

    async def chat(request):
        body = await request.read()
        try:
            payload = json.loads(body)
            messages = payload["messages"]
            token_count = len(tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True))
        except (ValueError, TypeError, KeyError) as error:
            raise web.HTTPBadRequest(text="Expected chat messages") from error
        is_long = token_count >= args.long_threshold
        async with scheduler.admit(is_long) as queue_ms:
            async with request.app["upstream"].post(
                UPSTREAM + request.path, data=body,
                headers={"Content-Type": "application/json", "Accept-Encoding": "identity"}
            ) as upstream:
                response = web.StreamResponse(status=upstream.status, headers={
                    "Content-Type": upstream.headers.get("Content-Type", "application/json"),
                    "X-Gateway-Queue-Ms": f"{queue_ms:.3f}",
                    "X-Gateway-Prompt-Tokens": str(token_count),
                })
                await response.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await response.write(chunk)
                await response.write_eof()
                return response

    app.cleanup_ctx.append(connection_pool)
    app.router.add_post("/v1/chat/completions", chat)
    for path in ("/health", "/metrics", "/v1/models"):
        app.router.add_get(path, upstream_read)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("fifo", "length"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--long-limit", type=int, default=2)
    parser.add_argument("--long-threshold", type=int, default=1024)
    parser.add_argument("--aging-s", type=float, default=0.75)
    args = parser.parse_args()
    if not 1 <= args.long_limit <= args.capacity or args.aging_s < 0 or args.long_threshold < 1:
        parser.error("invalid queue parameters")
    web.run_app(make_app(args), host="127.0.0.1", port=args.port, handler_cancellation=True)
