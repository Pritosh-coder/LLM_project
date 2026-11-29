"""Persisted monotonic budget accounting with protected evaluation reserve."""
from __future__ import annotations

import time


class Budget:
    def __init__(self,minutes,stage_minutes, *, consumed=0., clock=time.monotonic,
                 hard_minutes=None):
        if not 0<minutes<=570:raise ValueError('Internal budget must be at most 9.5 hours')
        if sum(stage_minutes.values())>570:
            raise ValueError('Stage allocations exceed the ten-hour safety envelope')
        self.clock=clock;self.start=clock();self.total=minutes*60
        self.hard_total=(minutes+30 if hard_minutes is None else hard_minutes)*60
        self.prior=float(consumed);self.stage_minutes=stage_minutes
        self.stage_started={};self.stage_prior={};self.ema={}

    def elapsed(self):return self.prior+self.clock()-self.start
    def remaining(self):return max(0.,self.total-self.elapsed())
    def hard_remaining(self):return max(0.,self.hard_total-self.elapsed())

    def begin(self,stage,prior_seconds=0.):
        self.stage_started[stage]=self.clock();self.stage_prior[stage]=prior_seconds

    def stage_remaining(self,stage):
        spent=self.stage_prior.get(stage,0.)+self.clock()-self.stage_started[stage]
        return max(0.,self.stage_minutes[stage]*60-spent)

    def reserve(self,stage,*,calibration_available=True):
        sequence=['preflight','pilot','main','ablations','calibration','benchmark','report']
        later=sequence[sequence.index(stage)+1:]
        protected={'benchmark','report'}
        if calibration_available:protected.add('calibration')
        return sum(self.stage_minutes[name]*60 for name in later if name in protected)

    def allow(self,stage,estimate_seconds,*,calibration_available=True,margin=60.):
        if estimate_seconds<0:raise ValueError('Negative estimated cost')
        if stage not in self.stage_started:raise ValueError('Stage was not started')
        return (estimate_seconds+margin<=self.stage_remaining(stage) and
                estimate_seconds+margin<=self.remaining()-self.reserve(stage,calibration_available=calibration_available) and
                estimate_seconds+margin<=self.hard_remaining())

    def observe(self,kind,seconds,units=1):
        if seconds<0 or units<=0:raise ValueError('Invalid throughput measurement')
        observed=seconds/units
        self.ema[kind]=observed if kind not in self.ema else .7*self.ema[kind]+.3*observed

    def estimate(self,kind,units,default):
        return max(0.,self.ema.get(kind,default)*units)
