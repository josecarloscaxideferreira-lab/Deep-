"""deep.py: predict the run time of one feed-forward block at unmeasured batch sizes.

  python3 deep.py selftest    structure and pass/fail logic; no performance claim
  python3 deep.py validate    the claim run; writes report.json, exit code 0 or 1

The claim is about WHOLE-BLOCK time. It is calibrated at batches 1, 8, 16, 32 and 48 and
judged at 12, 24 and 40 (and at 8 again, as a repeat) in fresh processes. It passes
only if every one of those errors is within 10%. Per-operation times are
reported as a diagnostic and are not used for prediction: an operation repeated
on its own does not run as it does inside the block.

Two simple predictors are reported beside it, so the result can be judged:
time proportional to batch size (what a FLOP count gives), and the time of the
nearest calibrated batch.

Env: H, I (default 2048, 7168), DTYPE, SHARED=1, REPORT_FILE.
"""
import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import math
import platform
import random as pyrandom
import subprocess
import time

import numpy as np
import torch

CALIB_VERSION = 4
REPORT_FILE = os.environ.get("REPORT_FILE", "report.json")
DEFAULT_H, DEFAULT_I = 2048, 7168
CAL_BATCHES = [1, 8, 16, 32, 48]
REPEAT_BATCHES = [8, 12, 24, 40]
HOLDOUT_LIMIT = 0.10
ROUNDS = 5          # timing rounds per process; batch order is shuffled in each
CAL_PROCESSES = 3
CHECK_PROCESSES = 3
ALLOWED_DTYPES = ("float32", "float16", "bfloat16")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


# ---- the block: no framework, no handlers in sight ----
def ffn(x, w):
    n = norm(x)
    return x + (silu(n @ w["gate"]) * (n @ w["up"])) @ w["down"]


def norm(a):
    if isinstance(a, Value):
        return a.op("norm", norm, a.shape, 4)
    return a / torch.sqrt((a * a).mean(-1, keepdim=True) + 1e-5)


def silu(a):
    if isinstance(a, Value):
        return a.op("silu", silu, a.shape, 4)
    return a * torch.sigmoid(a)


def measure_stats(f, seconds=0.3, least=7):
    f()
    f()
    sync()
    t, spent = [], 0.0
    while len(t) < least or (spent < seconds and len(t) < 1000):
        s = time.perf_counter()
        f()
        sync()
        dt = time.perf_counter() - s
        t.append(dt)
        spent += dt
    t.sort()
    return {"median": t[len(t) // 2], "min": t[0], "max": t[-1], "n": len(t)}


def measure(f, seconds=0.3, least=7):
    return measure_stats(f, seconds, least)["median"]


class Value:
    """Stands in for an array. Subclasses decide what an operation means."""

    def same(self, o):
        if tuple(self.shape) != tuple(o.shape):
            raise ValueError(f"shape mismatch: {self.shape} and {o.shape}")

    def __matmul__(self, o):
        if len(self.shape) != 2 or len(o.shape) != 2:
            raise ValueError(f"matmul needs rank-2 shapes: {self.shape} @ {o.shape}")
        if self.shape[1] != o.shape[0]:
            raise ValueError(f"shape mismatch: {self.shape} @ {o.shape}")
        out = (self.shape[0], o.shape[1])
        return self.op("matmul", torch.matmul, out, 2 * o.shape[0], self, o)

    def __mul__(self, o):
        self.same(o)
        return self.op("mul", torch.mul, self.shape, 1, self, o)

    def __add__(self, o):
        self.same(o)
        return self.op("add", torch.add, self.shape, 1, self, o)


class Count(Value):
    """Shapes only: FLOPs and logical bytes per operation."""

    def __init__(self, shape, log, itemsize):
        self.shape, self.log, self.itemsize = shape, log, itemsize

    def op(self, name, f, out, per_output, *args):
        operands = list(args) if args else [self]
        in_bytes = sum(math.prod(v.shape) for v in operands) * self.itemsize
        out_bytes = math.prod(out) * self.itemsize
        flops = per_output * math.prod(out)
        key = f"{len(self.log)}:{name}"
        self.log.append((key, flops, in_bytes + out_bytes))
        return Count(out, self.log, self.itemsize)


class Timed(Value):
    """Real arrays; each operation timed."""

    def __init__(self, a, times):
        self.a, self.shape, self.times = a, a.shape, times

    def op(self, name, f, out, per_output, *args):
        arrays = [v.a for v in (args or (self,))]
        result = f(*arrays)
        self.times[f"{len(self.times)}:{name}"] = measure(lambda: f(*arrays))
        return Timed(result, self.times)


def count(batch, H, I, itemsize):
    log = []
    w = {k: Count(s, log, itemsize) for k, s in (
        ("gate", (H, I)), ("up", (H, I)), ("down", (I, H))
    )}
    ffn(Count((batch, H), log, itemsize), w)
    return {k: {"flops": f, "bytes": b} for k, f, b in log}


def timed(x, w):
    times = {}
    out = ffn(Timed(x, times), {k: Timed(v, times) for k, v in w.items()})
    return out.a, times


def predictors(cal, b):
    """Predictions for batch b from calibrated whole-block times {batch: s}."""
    ns = sorted(cal)
    if not ns[0] <= b <= ns[-1]:
        raise ValueError(f"batch {b} is outside calibrated range {ns[0]}..{ns[-1]}")
    nearest = min(ns, key=lambda n: (abs(n - b), n))
    return {
        "interpolated": float(np.interp(b, ns, [cal[n] for n in ns])),
        "proportional": cal[ns[-1]] * b / ns[-1],
        "nearest": cal[nearest],
    }


def evaluate(calibrations, checks):
    """Apply the pass rule. Both arguments are lists of {batch: seconds}."""
    cal = {b: float(np.median([c[b] for c in calibrations])) for b in calibrations[0]}
    rows = []
    for number, measured in enumerate(checks, 1):
        for b, t in measured.items():
            errors = {k: p / t - 1 for k, p in predictors(cal, b).items()}
            rows.append({"check": number, "batch": b, "measured_ms": t * 1e3,
                         "held_out": b not in cal, "error": errors})
    worst = {k: max(abs(r["error"][k]) for r in rows) for k in rows[0]["error"]}
    return {
        "calibrated_ms": {str(b): t * 1e3 for b, t in cal.items()},
        "rows": rows,
        "worst_abs_error": worst,
        "limit": HOLDOUT_LIMIT,
        "passed": worst["interpolated"] <= HOLDOUT_LIMIT,
    }


def make_block():
    H = int(os.environ.get("H", DEFAULT_H))
    I = int(os.environ.get("I", DEFAULT_I))
    if H <= 0 or I <= 0:
        sys.exit("H and I must be positive integers")
    name = os.environ.get("DTYPE", "float32")
    if name not in ALLOWED_DTYPES:
        sys.exit(f"DTYPE must be one of {ALLOWED_DTYPES}, got {name}")
    dtype = getattr(torch, name)
    torch.manual_seed(0)
    torch.set_num_threads(1)

    def random(*shape):
        return torch.rand(shape, dtype=dtype, device=DEVICE)

    shared = os.environ.get("SHARED") == "1"
    if shared:
        buf = random(H, I) * 0.001
        w = {"gate": buf, "up": buf, "down": buf.T}
    else:
        w = {k: random(*s) * 0.001 for k, s in
             (("gate", (H, I)), ("up", (H, I)), ("down", (I, H)))}
    device = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    setup = (f"device={device} cpu={cpu_model()} platform={platform.system()} "
             f"{platform.machine()} torch={torch.__version__} threads=1 "
             f"H={H} I={I} dtype={name} shared={shared}")
    return w, lambda b: random(b, H), setup


def child(batches, diagnose):
    """One fresh process: time the whole block at each batch size."""
    w, make_input, setup = make_block()
    inputs = {b: make_input(b) for b in batches}
    samples = {b: [] for b in batches}
    order = list(batches)
    for _ in range(ROUNDS):
        pyrandom.shuffle(order)     # so that drift affects all batch sizes alike
        for b in order:
            samples[b].append(measure(lambda: ffn(inputs[b], w), seconds=0.1, least=5))
    out = {"setup": setup, "whole": {b: float(np.median(v)) for b, v in samples.items()}}
    if diagnose:
        out["op_share"] = {}
        for b in batches:
            result, times = timed(inputs[b], w)
            if not torch.allclose(result, ffn(inputs[b], w), rtol=1e-2, atol=1e-2):
                sys.exit(f"batch {b}: timed output != plain output")
            out["op_share"][b] = sum(times.values()) / out["whole"][b]
    print(json.dumps(out))


def run_child(batches, diagnose=False):
    args = [sys.executable, __file__, "child", *map(str, batches)]
    cp = subprocess.run(args + (["--diagnose"] if diagnose else []),
                        text=True, capture_output=True)
    if cp.returncode != 0:
        sys.stderr.write(cp.stderr)
        sys.exit("child process failed")
    data = json.loads(cp.stdout.splitlines()[-1])
    for key in ("whole", "op_share"):
        if key in data:
            data[key] = {int(b): v for b, v in data[key].items()}
    if not all(math.isfinite(t) and t > 0 for t in data["whole"].values()):
        sys.exit("child reported an invalid timing")
    return data


def flow(report_path):
    cals = [run_child(CAL_BATCHES) for _ in range(CAL_PROCESSES)]
    checks = [run_child(REPEAT_BATCHES, diagnose=True) for _ in range(CHECK_PROCESSES)]
    if len({d["setup"] for d in cals + checks}) != 1:
        sys.exit("setup changed between processes")
    report = evaluate([d["whole"] for d in cals], [d["whole"] for d in checks])
    shares = [v for d in checks for v in d["op_share"].values()]
    report.update(calib_version=CALIB_VERSION, setup=cals[0]["setup"],
                  calibration_runs_ms=[{str(b): t * 1e3 for b, t in d["whole"].items()}
                                       for d in cals],
                  op_sum_over_whole={"min": min(shares), "max": max(shares)})
    tmp = report_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    os.replace(tmp, report_path)

    print(report["setup"])
    for r in report["rows"]:
        e = r["error"]
        print(f"  check {r['check']} batch {r['batch']:3}: {r['measured_ms']:7.2f} ms  "
              f"interpolated {e['interpolated']:+.0%}  proportional {e['proportional']:+.0%}  "
              f"nearest {e['nearest']:+.0%}  ({'held out' if r['held_out'] else 'repeat'})")
    w = report["worst_abs_error"]
    print(f"worst error: interpolated {w['interpolated']:.1%}, proportional "
          f"{w['proportional']:.1%}, nearest {w['nearest']:.1%}")
    print(f"diagnostic: sum of isolated ops / whole block = {min(shares):.2f} to {max(shares):.2f}")
    print(f"WHOLE-BLOCK CLAIM {'PASS' if report['passed'] else 'FAIL'} "
          f"(limit {HOLDOUT_LIMIT:.0%}); wrote {report_path}")
    return report


def selftest():
    counts = count(1, 64, 128, 4)
    assert [k.split(":")[1] for k in counts] == [
        "norm", "matmul", "silu", "matmul", "mul", "matmul", "add"], "operation order"
    assert sum(v["flops"] for v in counts.values()) == 50112, "flop total"

    # The pass rule must accept good timings and reject bad ones.
    line = lambda b: 0.010 + 0.001 * b
    cals = [{b: line(b) for b in CAL_BATCHES}]
    good = {b: line(b) for b in REPEAT_BATCHES}
    assert evaluate(cals, [good])["passed"], "exact timings must pass"
    for b in REPEAT_BATCHES:
        for factor in (0.85, 1.15):
            bad = {**good, b: good[b] * factor}
            assert not evaluate(cals, [good, bad])["passed"], "15% error must fail"

    # End to end at a small size. No accuracy is asserted here.
    old = {k: os.environ.get(k) for k in ("H", "I")}
    os.environ.update(H="256", I="512")
    try:
        report = flow("selftest_report.json")
        assert len(report["rows"]) == CHECK_PROCESSES * len(REPEAT_BATCHES)
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    print("selftest ok (structure and pass rule; no performance claim)")


if __name__ == "__main__":
    mode, rest = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if mode == "selftest" and not rest:
        selftest()
    elif mode == "validate" and not rest:
        sys.exit(0 if flow(REPORT_FILE)["passed"] else 1)
    elif mode == "child" and rest:
        child([int(a) for a in rest if a != "--diagnose"], "--diagnose" in rest)
    else:
        sys.exit("usage: deep.py selftest | validate")
