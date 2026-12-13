"""Regression tests for budget accounting, queue progress and SSE framing."""
import asyncio
import unittest

from aiohttp.web import HTTPRequestEntityTooLarge

from prefill_admission import FirstContent
from qa_gateway import Scheduler


class FirstContentTest(unittest.TestCase):
    def test_fragmented_utf8_stream(self):
        detector = FirstContent()
        self.assertFalse(detector.feed(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'))
        data = 'data: {"choices":[{"delta":{"content":"答"}}]}\r\n\r\n'.encode()
        split = data.index("答".encode()) + 1
        self.assertFalse(detector.feed(data[:split]))
        self.assertTrue(detector.feed(data[split:]))

    def test_empty_stream(self):
        detector = FirstContent()
        self.assertFalse(detector.feed(b'data: {"choices":[{"delta":{"content":""}}]}\n\n'
                                       b'data: [DONE]\n\n'))


class SchedulerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.active = []
        self.tasks = []

    async def asyncTearDown(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for manager in reversed(self.active):
            await manager.__aexit__(None, None, None)

    def enter(self, scheduler, is_long, tokens):
        manager = scheduler.admit(is_long, tokens)

        async def acquire():
            ticket, _ = await manager.__aenter__()
            self.active.append(manager)
            return ticket

        task = asyncio.create_task(acquire())
        self.tasks.append(task)
        return task

    async def test_first_content_returns_tokens_but_keeps_stream_slot(self):
        scheduler = Scheduler("budget", 2, 2, 0.75, prefill_budget=9000)
        one = await self.enter(scheduler, True, 6000)
        two = self.enter(scheduler, True, 6000)
        await asyncio.sleep(0)
        self.assertFalse(two.done())
        scheduler.release_prefill(one, first_content=True)
        await asyncio.wait_for(two, timeout=1)
        scheduler.release_prefill(one, first_content=True)
        stats = scheduler.snapshot()
        self.assertEqual(stats["running"], 2)
        self.assertEqual(stats["prefill_tokens"], 6000)
        self.assertEqual(stats["first_content_releases"], 1)

    async def test_cancelled_waiter_and_exception_release_once(self):
        scheduler = Scheduler("budget", 2, 2, 0.75, prefill_budget=9000)
        class UpstreamFailure(Exception):
            pass
        with self.assertRaises(UpstreamFailure):
            async with scheduler.admit(True, 6500):
                waiting = self.enter(scheduler, True, 6000)
                await asyncio.sleep(0)
                waiting.cancel()
                await asyncio.gather(waiting, return_exceptions=True)
                raise UpstreamFailure()
        stats = scheduler.snapshot()
        self.assertEqual((stats["running"], stats["pending"], stats["prefill_tokens"]), (0, 0, 0))
        self.assertEqual(stats["completion_releases"], 1)

    async def test_protects_a_waiting_long_request_when_budget_drains(self):
        scheduler = Scheduler("adaptive", 4, 2, 0, prefill_budget=9000, short_reserve=1024)
        one = await self.enter(scheduler, True, 6500)
        old = self.enter(scheduler, True, 6000)
        short = self.enter(scheduler, False, 300)
        await asyncio.sleep(0)
        self.assertFalse(old.done())
        self.assertFalse(short.done())
        scheduler.release_prefill(one, first_content=True)
        await asyncio.wait_for(old, timeout=1)
        await asyncio.wait_for(short, timeout=1)
        self.assertGreater(scheduler.snapshot()["aged_long_dispatches"], 0)

    async def test_reserve_protects_active_short_streams(self):
        scheduler = Scheduler("adaptive", 4, 2, 1, prefill_budget=9000, short_reserve=1024)
        short = await self.enter(scheduler, False, 400)
        long_job = self.enter(scheduler, True, 8000)
        await asyncio.sleep(0)
        self.assertFalse(long_job.done())
        scheduler.release_prefill(short, first_content=True)
        self.assertFalse(long_job.done())
        self.assertGreater(scheduler.snapshot()["reserve_blocks"], 0)
        await self.active.pop().__aexit__(None, None, None)
        await asyncio.wait_for(long_job, timeout=1)

    async def test_aging_timer_wakes_without_another_request(self):
        scheduler = Scheduler("adaptive", 4, 2, 0.05, prefill_budget=9000, short_reserve=1024)
        await self.enter(scheduler, False, 400)
        long_job = self.enter(scheduler, True, 8000)
        await asyncio.sleep(0)
        self.assertFalse(long_job.done())
        await asyncio.wait_for(long_job, timeout=1)
        self.assertEqual(scheduler.snapshot()["aged_long_dispatches"], 1)

    async def test_reserve_switch_does_not_block_a_short_behind_old_long(self):
        scheduler = Scheduler("reserve", 4, 2, 0, prefill_budget=9000, short_reserve=1024, trace=True)
        await self.enter(scheduler, True, 6500)
        old = self.enter(scheduler, True, 6000)
        await asyncio.sleep(0)
        await asyncio.wait_for(self.enter(scheduler, False, 400), timeout=1)
        self.assertFalse(old.done())
        self.assertNotIn("protection_block", {e["event"] for e in scheduler.trace})

    async def test_protection_switch_does_not_reserve_short_tokens(self):
        scheduler = Scheduler("protect", 4, 2, 1, prefill_budget=9000, short_reserve=1024, trace=True)
        await self.enter(scheduler, False, 400)
        await asyncio.wait_for(self.enter(scheduler, True, 8000), timeout=1)
        self.assertEqual(scheduler.snapshot()["reserve_blocks"], 0)
        self.assertEqual(scheduler.snapshot()["prefill_tokens"], 8400)

    async def test_protection_trace_records_short_queue_before_and_after(self):
        scheduler = Scheduler("protect", 4, 2, 0, prefill_budget=9000, short_reserve=1024, trace=True)
        one = await self.enter(scheduler, True, 6500)
        old = self.enter(scheduler, True, 6000)
        await asyncio.sleep(0)
        short = self.enter(scheduler, False, 400)
        await asyncio.sleep(0)
        scheduler.release_prefill(one, first_content=True)
        await asyncio.wait_for(old, timeout=1)
        await asyncio.wait_for(short, timeout=1)
        events = list(scheduler.trace)
        self.assertEqual([e["seq"] for e in events], list(range(scheduler.snapshot()["event_count"])))
        protect = [e for e in events if e["event"].startswith("protection_")]
        self.assertEqual([e["event"] for e in protect], ["protection_block", "protection_unblock"])
        self.assertEqual(protect[-1]["short_pending"], 1)
        aged = next(e for e in events if e["event"] == "aged_admit" and e["ticket"] != one.trace_id)
        self.assertEqual(aged["short_pending"], 1)

    async def test_budget_never_accepts_an_impossible_request(self):
        scheduler = Scheduler("adaptive", 4, 2, 1, prefill_budget=9000, short_reserve=1024)
        with self.assertRaises(HTTPRequestEntityTooLarge):
            async with scheduler.admit(True, 9001):
                self.fail("oversized prompt was queued")
        self.assertEqual(scheduler.snapshot()["pending"], 0)


if __name__ == "__main__":
    unittest.main()
