"""One EVAIS episode. Only the decision thread may modify IEF, ROF and H."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
import time
from typing import Optional

from config import CALL_LIMIT, TIME_LIMIT
from geometry import backproject, keyframe_due, orbit
from maps import Fields


class BudgetEnd(Exception):
    pass


@dataclass(frozen=True)
class Result:
    reason: str
    position: Optional[tuple]
    elapsed: float
    calls: int
    trajectory: tuple


class Budget:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.started = clock()
        self.calls = 0

    def remaining(self):
        left = TIME_LIMIT - (self.clock() - self.started)
        if left <= 0:
            raise BudgetEnd("time_limit")
        return left

    def reserve(self):
        left = self.remaining()
        if self.calls >= CALL_LIMIT:
            raise BudgetEnd("call_limit")
        self.calls += 1
        return left


class EVAIS:
    def __init__(self, cfg, sim, perception, vlm, budget):
        self.cfg = cfg
        self.sim = sim
        self.vision = perception
        self.vlm = vlm
        self.budget = budget
        self.fields = Fields(cfg, sim.pose)
        self.last_keyframe = None
        self.pending = None
        self.observed = None

    def _observe(self, frame):
        if frame is not self.observed:
            self.fields.observe(frame)
            self.observed = frame

    def _call(self, method, *args):
        # Reserve on the decision thread, including phrase generation and AVRM.
        timeout = self.budget.reserve()
        job = self.workers.submit(method, *args, timeout=timeout)
        try:
            answer = job.result(timeout=self.budget.remaining())
        except FutureTimeout as exc:
            raise BudgetEnd("time_limit") from exc
        self.budget.remaining()
        return answer

    def _write_boxes(self, frame, boxes):
        for mask, score in self.vision.segment(frame.rgb, boxes):
            self.budget.remaining()
            self.fields.write(backproject(frame, mask, self.cfg), score)

    def _submit_keyframe(self, frame):
        if self.pending is not None or not keyframe_due(self.last_keyframe, frame.pose, self.cfg):
            return
        saved = frame.snapshot()
        left = self.budget.reserve()
        future = self.workers.submit(self.vlm.locate, saved.rgb, timeout=left)
        self.pending = saved, future
        self.last_keyframe = saved.pose

    def _consume_keyframe(self):
        if self.pending is not None:
            saved, future = self.pending
            if future.done():
                self.pending = None
                self._write_boxes(saved, future.result())

    def _verify(self, candidate):
        views = []
        for index, viewpoint in enumerate(orbit(candidate.center, self.sim.pose, self.cfg)):
            self.budget.remaining()
            frame = self.sim.orbit_view(viewpoint, candidate.center, index, self.budget)
            self._observe(frame)
            views.append(frame.rgb.copy())
        score, count = self._call(self.vlm.verify, views, self.cfg.center_fraction)
        if score >= self.cfg.tau_f and count >= self.cfg.n_min:
            return True
        self.fields.reject(candidate.center)
        return False

    def _search(self):
        phrases = self._call(self.vlm.phrases)
        while self.budget.calls < CALL_LIMIT:
            self.budget.remaining()
            frame = self.sim.capture(self.budget)
            self._observe(frame)
            self._consume_keyframe()
            # Reserve the last available request for a possible final verification.
            if self.budget.calls < CALL_LIMIT - 1:
                self._submit_keyframe(frame)
            boxes = self.vision.detect(frame.rgb, phrases)
            self.budget.remaining()
            self._write_boxes(frame, boxes)
            self._consume_keyframe()
            candidate = self.fields.tracking_candidate()
            if candidate is not None and candidate.utility >= self.cfg.tau_V:
                if self._verify(candidate):
                    return candidate.center
                continue
            waypoint = self.fields.waypoint(frame.pose, candidate)
            self.sim.advance(waypoint, self.budget)
        raise BudgetEnd("call_limit")

    def run(self):
        # A locating call can still be in flight during joint orbit validation.
        self.workers = ThreadPoolExecutor(max_workers=2)
        try:
            point = self._search()
            self.budget.remaining()
            reason = "Stop"
        except BudgetEnd as exc:
            reason, point = str(exc), None
        finally:
            if self.pending is not None:
                self.pending[1].cancel()
            self.workers.shutdown(wait=False)
        elapsed = self.budget.clock() - self.budget.started
        if elapsed >= TIME_LIMIT:
            reason, point, elapsed = "time_limit", None, TIME_LIMIT
        return Result(reason, point, elapsed, self.budget.calls, tuple(self.sim.trajectory))
