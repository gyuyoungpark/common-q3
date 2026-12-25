"""Install limits on the current disposable CLI process only. No child control."""
import os
import threading
import time
from pathlib import Path

CAP = 4 * 1024 ** 3
SECONDS = 10800


def _windows_limit():
    import ctypes as c
    from ctypes import wintypes as w

    class Basic(c.Structure):
        _fields_ = [("per_process", c.c_int64), ("per_job", c.c_int64),
                    ("flags", w.DWORD), ("working_min", c.c_size_t),
                    ("working_max", c.c_size_t), ("active", w.DWORD),
                    ("affinity", c.c_size_t), ("priority", w.DWORD), ("sched", w.DWORD)]

    class Extended(c.Structure):
        _fields_ = [("basic", Basic), ("io", c.c_uint64 * 6),
                    ("process_cap", c.c_size_t), ("job_cap", c.c_size_t),
                    ("peak_process", c.c_size_t), ("peak_job", c.c_size_t)]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    new = kernel.CreateJobObjectW
    new.argtypes, new.restype = [c.c_void_p, w.LPCWSTR], w.HANDLE
    set_info = kernel.SetInformationJobObject
    set_info.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
    assign = kernel.AssignProcessToJobObject
    assign.argtypes = [w.HANDLE, w.HANDLE]
    job = new(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    limits = Extended()
    limits.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limits.process_cap = CAP
    if not set_info(job, 9, c.byref(limits), c.sizeof(limits)) or not assign(job, w.HANDLE(-1)):
        raise c.WinError(c.get_last_error())
    return job  # retained until this CLI process exits


class Guard:
    def __init__(self, output):
        import psutil
        self.start = time.monotonic()
        self.worker = psutil.Process()
        if os.name == 'nt':
            self.job = _windows_limit()
            self.worker.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            # A hard address-space limit would include CUDA's virtual mappings.
            # Require a preconfigured private Linux memory cgroup instead.
            paths = [p.split("::", 1)[1] for p in Path("/proc/self/cgroup").read_text().splitlines()
                     if p.startswith("0::")]
            if not paths:
                raise RuntimeError("A private cgroup v2 with a memory cap is required.")
            directory = Path("/sys/fs/cgroup") / paths[0].lstrip("/")
            value = (directory / "memory.max").read_text().strip()
            if not value.isdigit() or int(value) > CAP:
                raise RuntimeError("Start within a cgroup v2 with memory.max <= 4294967296.")
            self.worker.nice(max(10, self.worker.nice()))
        cores = self.worker.cpu_affinity()
        self.worker.cpu_affinity([cores[-1]])
        if len(self.worker.cpu_affinity()) != 1:
            raise RuntimeError("Failed to limit CPU affinity")
        self.output = output
        self.stop = threading.Event()
        self.stage = "initialization"
        self.peak = 0
        threading.Thread(target=self.watch, daemon=True).start()

    def watch(self):
        while not self.stop.wait(0.5):
            if time.monotonic() - self.start >= SECONDS:
                try:
                    with (self.output/"timed-out.txt").open("x", encoding="utf-8") as f:
                        f.write("10800 s limit reached during " + self.stage + "\n")
                finally:
                    os._exit(124)  # this process only

    def __call__(self, stage):
        self.stage = stage
        if time.monotonic() - self.start >= SECONDS:
            raise TimeoutError(stage)
        m = self.worker.memory_info()
        usage = getattr(m, 'private', m.rss)
        self.peak = max(self.peak, usage, getattr(m, 'peak_pagefile', 0))
        if usage > CAP or m.rss > CAP:
            raise MemoryError(stage)

    def record(self):
        self("writing summary")
        return dict(seconds=time.monotonic()-self.start, cpu=self.worker.cpu_affinity(),
                    priority=int(self.worker.nice()), host_limit_bytes=CAP, wall_limit_s=SECONDS,
                    observed_peak_host_bytes=self.peak)
