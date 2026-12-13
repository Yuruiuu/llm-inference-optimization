"""Loopback gateway for fixed and token-budget admission to vLLM."""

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

from prefill_admission import FirstContent

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((ROOT / "configs/baseline.json").read_text())
UPSTREAM = f"http://{BASELINE['host']}:{BASELINE['port']}"


@dataclass(eq=False)
class Ticket:
    is_long: bool
    tokens: int
    queued_at: float
    ready: asyncio.Future
    admitted: bool = False
    prefill_pending: bool = False
    trace_id: int = 0


class Scheduler:
    def __init__(self, policy, capacity, long_limit, aging_s, max_queue=128,
                 prefill_budget=0, short_reserve=0, trace=False):
        self.policy = policy
        self.capacity = capacity
        self.long_limit = long_limit
        self.aging_s = aging_s
        self.max_queue = max_queue
        self.pending = deque()
        self.running = 0
        self.running_long = 0
        self.prefill_budget = prefill_budget
        self.short_reserve = short_reserve
        self.prefill_tokens = 0
        self.aging_timer = None
        self.trace = deque(maxlen=20000) if trace else None
        self.sequence = 0
        self.event_count = 0
        self.blocked_for_aged = None
        self.priority_ticket = None
        self.stats = dict(admitted=0, first_content_releases=0, completion_releases=0,
                          aged_long_dispatches=0, long_budget_blocks=0,
                          short_budget_blocks=0, reserve_blocks=0,
                          peak_prefill_tokens=0, peak_running=0)

    @property
    def uses_budget(self):
        return self.policy in ("budget", "reserve", "protect", "adaptive")

    @property
    def protects_long(self):
        return self.policy in ("protect", "adaptive")

    @property
    def reserves_short(self):
        return self.policy in ("reserve", "adaptive")

    def record(self, event, ticket=None):
        if self.trace is None:
            return
        self.trace.append({
            "seq": self.event_count, "time_s": time.monotonic(), "event": event,
            "ticket": ticket.trace_id if ticket is not None else None,
            "kind": ("long" if ticket.is_long else "short") if ticket is not None else None,
            "short_pending": sum(not t.is_long for t in self.pending),
            "long_pending": sum(t.is_long for t in self.pending),
            "running": self.running, "prefill_tokens": self.prefill_tokens,
        })
        self.event_count += 1

    def set_aged_blocker(self, ticket):
        if self.blocked_for_aged is ticket:
            return
        if self.blocked_for_aged is not None:
            self.record("protection_unblock", self.blocked_for_aged)
        self.blocked_for_aged = ticket
        if ticket is not None:
            self.record("protection_block", ticket)

    def snapshot(self):
        return {**self.stats, "running": self.running, "running_long": self.running_long,
                "pending": len(self.pending), "prefill_tokens": self.prefill_tokens,
                "event_count": self.event_count}

    def fits(self, ticket, reserve=0):
        return self.prefill_tokens + ticket.tokens <= self.prefill_budget - reserve

    def budget_ticket(self, short, long, aged):
        if self.protects_long and aged:
            # Let outstanding prefills drain so a waiting long request can fit.
            if not self.fits(long):
                self.stats["long_budget_blocks"] += 1
                self.set_aged_blocker(long)
                return None
            self.set_aged_blocker(None)
            self.stats["aged_long_dispatches"] += 1
            self.priority_ticket = long
            return long
        self.set_aged_blocker(None)
        if aged and self.fits(long):
            self.stats["aged_long_dispatches"] += 1
            self.priority_ticket = long
            return long
        if short is not None and self.fits(short):
            return short
        if short is not None:
            self.stats["short_budget_blocks"] += 1
        short_active = short is not None or self.running > self.running_long
        reserve = self.short_reserve if self.reserves_short and short_active else 0
        if long is not None:
            if self.fits(long, reserve):
                return long
            self.stats["long_budget_blocks"] += 1
            if reserve and self.fits(long):
                self.stats["reserve_blocks"] += 1
                self.record("reserve_block", long)
        return None

    def release_prefill(self, ticket, first_content=False):
        if not ticket.prefill_pending:
            return
        ticket.prefill_pending = False
        self.prefill_tokens -= ticket.tokens
        key = "first_content_releases" if first_content else "completion_releases"
        self.stats[key] += 1
        if first_content:
            self.record("first_content", ticket)
            self.dispatch()

    def next_ticket(self):
        if self.policy == "fifo":
            return self.pending[0]
        oldest_long = next((ticket for ticket in self.pending if ticket.is_long), None)
        aged = oldest_long is not None and time.monotonic() - oldest_long.queued_at >= self.aging_s
        short = next((ticket for ticket in self.pending if not ticket.is_long), None)
        if self.uses_budget:
            return self.budget_ticket(short, oldest_long, aged)
        long_available = self.running_long < self.long_limit
        if aged and long_available:
            self.priority_ticket = oldest_long
            return oldest_long
        return short if short is not None else oldest_long if long_available else None

    def dispatch(self):
        if self.aging_timer is not None:
            self.aging_timer.cancel()
            self.aging_timer = None
        # Cancellation can arrive before the waiting coroutine runs its finally block.
        for ticket in tuple(self.pending):
            if ticket.ready.cancelled():
                self.pending.remove(ticket)
                self.record("cancelled", ticket)
        if self.blocked_for_aged is not None and self.blocked_for_aged not in self.pending:
            self.set_aged_blocker(None)
        while self.pending and self.running < self.capacity:
            ticket = self.next_ticket()
            if ticket is None:
                break
            self.pending.remove(ticket)
            ticket.admitted = True
            self.running += 1
            self.running_long += int(ticket.is_long)
            self.stats["admitted"] += 1
            self.stats["peak_running"] = max(self.stats["peak_running"], self.running)
            if self.uses_budget:
                ticket.prefill_pending = True
                self.prefill_tokens += ticket.tokens
                self.stats["peak_prefill_tokens"] = max(self.stats["peak_prefill_tokens"], self.prefill_tokens)
            priority = self.priority_ticket is ticket
            self.priority_ticket = None
            self.record("aged_admit" if priority else "admit", ticket)
            ticket.ready.set_result(time.monotonic())
        if self.protects_long and self.running < self.capacity:
            oldest_long = next((ticket for ticket in self.pending if ticket.is_long), None)
            if oldest_long is not None:
                remaining = oldest_long.queued_at + self.aging_s - time.monotonic()
                if remaining > 0:
                    self.aging_timer = asyncio.get_running_loop().call_later(remaining, self.dispatch)

    @asynccontextmanager
    async def admit(self, is_long, token_count):
        if self.uses_budget and token_count > self.prefill_budget:
            raise web.HTTPRequestEntityTooLarge(max_size=self.prefill_budget, actual_size=token_count)
        if len(self.pending) >= self.max_queue:
            raise web.HTTPServiceUnavailable(text="Gateway queue is full")
        ticket = Ticket(is_long, token_count, time.monotonic(), asyncio.get_running_loop().create_future())
        self.sequence += 1
        ticket.trace_id = self.sequence
        self.pending.append(ticket)
        self.record("queued", ticket)
        self.dispatch()
        try:
            admitted_at = await ticket.ready
            yield ticket, (admitted_at - ticket.queued_at) * 1000
        finally:
            if ticket.admitted:
                self.running -= 1
                self.running_long -= int(ticket.is_long)
                self.release_prefill(ticket)
                self.record("completed", ticket)
            elif ticket in self.pending:
                self.pending.remove(ticket)
                self.record("cancelled", ticket)
            self.dispatch()


def make_app(args):
    scheduler = Scheduler(args.policy, args.capacity, args.long_limit, args.aging_s,
                          prefill_budget=args.prefill_budget, short_reserve=args.short_reserve,
                          trace=args.trace_admission)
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

    async def stats(_request):
        return web.json_response(scheduler.snapshot())

    async def events(request):
        since = int(request.query.get("since", "0"))
        return web.json_response([row for row in scheduler.trace or () if row["seq"] >= since])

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
        async with scheduler.admit(is_long, token_count) as (ticket, queue_ms):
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
                detector = FirstContent() if (scheduler.uses_budget and upstream.status == 200
                                              and upstream.content_type == "text/event-stream") else None
                async for chunk in upstream.content.iter_any():
                    if detector is not None and detector.feed(chunk):
                        scheduler.release_prefill(ticket, first_content=True)
                        detector = None
                    await response.write(chunk)
                await response.write_eof()
                return response

    app.cleanup_ctx.append(connection_pool)
    app.router.add_get("/gateway/stats", stats)
    if args.trace_admission:
        app.router.add_get("/gateway/events", events)
    app.router.add_post("/v1/chat/completions", chat)
    for path in ("/health", "/metrics", "/v1/models"):
        app.router.add_get(path, upstream_read)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("fifo", "length", "budget", "reserve", "protect", "adaptive"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--long-limit", type=int, default=2)
    parser.add_argument("--long-threshold", type=int, default=1024)
    parser.add_argument("--aging-s", type=float, default=0.75)
    parser.add_argument("--prefill-budget", type=int, default=10000)
    parser.add_argument("--short-reserve", type=int, default=1024)
    parser.add_argument("--trace-admission", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.long_limit <= args.capacity or args.aging_s < 0 or args.long_threshold < 1:
        parser.error("invalid queue parameters")
    if (args.prefill_budget < BASELINE["max_model_len"]
            or not 0 <= args.short_reserve < args.prefill_budget):
        parser.error("prefill budget must cover the maximum context and exceed the reserve")
    web.run_app(make_app(args), host="127.0.0.1", port=args.port, handler_cancellation=True)
