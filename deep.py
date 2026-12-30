"""deep.py — one block, one file: run, count, time, calibrate, predict op-sum.

Modes:
  python3 deep.py selftest
      In-process smoke check + small-size calibrate/3-check flow.
      Uses selftest_calib.json / selftest_report.json. Verifies the machinery,
      makes no performance claim.

  python3 deep.py validate
      Real claim run: calibrate on [1, 8, 48], three fresh `check` processes
      on [8, 12, 24], apply the 10% rule, write report.json atomically.
      H, I from env (defaults 2048, 7168).

  python3 deep.py calibrate 1 8 48
  python3 deep.py check [--json] 8 12 24

Env:
  H, I        layer sizes (defaults 2048, 7168)
  DTYPE       float32 | float16 | bfloat16 (default float32)
  SHARED=1    one shared weight buffer (less memory, less realistic)
  CALIB_FILE  calibration path (default torch_calib.json)
  REPORT_FILE report path (default report.json)

Claim: predicts the sum of per-op times at unmeasured batch sizes on the same
setup. Whole-block time is measured, not predicted. GPU path untested here.
"""
import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import math
import platform
import subprocess
import time

import numpy as np
import torch

CALIB_VERSION = 3
CALIB_FILE = os.environ.get("CALIB_FILE", "torch_calib.json")
REPORT_FILE = os.environ.get("REPORT_FILE", "report.json")
DEFAULT_H, DEFAULT_I = 2048, 7168
CAL_BATCHES = [1, 8, 48]
REPEAT_BATCHES = [8, 12, 24]
HOLDOUT_LIMIT = 0.10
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


def parse_args(argv):
    if not argv:
        sys.exit("usage: deep.py selftest | validate | calibrate b... | check [--json] b...")
    mode = argv[0]
    if mode not in ("selftest", "validate", "calibrate", "check"):
        sys.exit(f"unknown mode: {mode}")
    as_json = "--json" in argv
    raw = [a for a in argv[1:] if a != "--json"]
    if any(a.startswith("--") for a in raw):
        sys.exit(f"unknown option(s): {[a for a in raw if a.startswith('--')]}")
    try:
        nums = [int(a) for a in raw]
    except ValueError:
        sys.exit("batch sizes must be integers")
    if mode in ("selftest", "validate"):
        if nums:
            sys.exit(f"{mode} takes no batch arguments")
    else:
        if not nums:
            sys.exit("no batch sizes given")
        if any(b <= 0 for b in nums):
            sys.exit("batch sizes must be positive integers")
        if len(set(nums)) != len(nums):
            sys.exit("duplicate batch sizes")
    return mode, nums, as_json


def _valid_timing(v):
    return (
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
        and v > 0
    )


def load_calibration(path, expected_setup=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"no calibration yet: run `calibrate` first ({path})")
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict):
        raise ValueError("calibration file root must be a JSON object")
    if doc.get("calib_version") != CALIB_VERSION:
        raise ValueError(
            f"old calibration format (version {doc.get('calib_version')!r}): "
            "delete calibration and run `calibrate` again"
        )
    if expected_setup is not None and doc.get("setup") != expected_setup:
        raise ValueError(
            "calibration setup mismatch:\n"
            f"  saved: {doc.get('setup')}\n"
            f"  now:   {expected_setup}"
        )
    ops = doc.get("ops")
    whole = doc.get("whole")
    batches = doc.get("calibration_batches")
    if not isinstance(ops, dict) or not isinstance(whole, dict) or not ops:
        raise ValueError("calibration file missing ops/whole data")
    if not isinstance(batches, list):
        raise ValueError("calibration file missing calibration_batches list")
    try:
        batch_set = {int(b) for b in batches}
        ops_keys = {int(k) for k in ops}
        whole_keys = {int(k) for k in whole}
    except (TypeError, ValueError):
        raise ValueError("calibration file has non-integer batch keys")
    if batch_set != ops_keys or batch_set != whole_keys:
        raise ValueError("calibration batch keys are inconsistent")

    parsed_ops, parsed_whole = {}, {}
    first_op_keys = None
    for k, v in ops.items():
        b = int(k)
        if not isinstance(v, dict) or not v:
            raise ValueError(f"calibration ops[{b}] must be a non-empty dict")
        op_keys = set()
        for opk, t in v.items():
            if not isinstance(opk, str):
                raise ValueError(f"calibration ops[{b}] has non-string op key")
            if not _valid_timing(t):
                raise ValueError(
                    f"calibration ops[{b}][{opk}] is not a finite positive timing"
                )
            op_keys.add(opk)
        if first_op_keys is None:
            first_op_keys = op_keys
        elif op_keys != first_op_keys:
            raise ValueError("calibration operation keys differ across batches")
        parsed_ops[b] = dict(v)
    for k, v in whole.items():
        b = int(k)
        if not _valid_timing(v):
            raise ValueError(f"calibration whole[{b}] is not a finite positive timing")
        parsed_whole[b] = float(v)
    if set(parsed_ops) != set(parsed_whole):
        raise ValueError("calibration ops and whole batch sets differ")
    return parsed_ops, parsed_whole


def _run_child(args, env):
    cp = subprocess.run(
        [sys.executable, __file__, *args],
        env=env,
        text=True,
        capture_output=True,
    )
    if cp.returncode != 0:
        sys.stderr.write(cp.stderr)
        sys.exit(f"child failed: {' '.join(args)}")
    return cp.stdout


def _flow(calib_path, report_path, env, label, print_children=True):
    """Orchestrate calibrate -> validate calib -> three fresh checks -> report."""
    env = dict(env)
    env["CALIB_FILE"] = calib_path
    env["REPORT_FILE"] = report_path

    for p in (calib_path, report_path, report_path + ".tmp"):
        if os.path.exists(p):
            os.remove(p)

    print(f"== {label}: calibrate {' '.join(map(str, CAL_BATCHES))} ==")
    out = _run_child(["calibrate", *map(str, CAL_BATCHES)], env)
    if print_children:
        print(out.strip())

    try:
        saved_ops, saved_whole = load_calibration(calib_path)
        if set(saved_ops) != set(CAL_BATCHES) or set(saved_whole) != set(CAL_BATCHES):
            raise ValueError(
                f"calibration batches {sorted(saved_ops)} do not match requested {CAL_BATCHES}"
            )
    except (OSError, ValueError, json.JSONDecodeError) as e:
        sys.exit(f"calibration validation failed: {e}")

    checks = []
    for i in range(1, 4):
        out = _run_child(["check", "--json", *map(str, REPEAT_BATCHES)], env)
        lines = [ln for ln in out.splitlines() if ln.strip()]
        if not lines:
            sys.exit(f"check {i} produced no output")
        try:
            data = json.loads(lines[-1])
        except json.JSONDecodeError:
            sys.exit(f"check {i} did not emit valid JSON")
        checks.append(data)
        print(f"== {label}: check {i} ==")
        for e in data["batches"]:
            wd = f"{e['whole_drift']:+.0%}" if e.get("whole_drift") is not None else "n/a"
            print(
                f"  batch {e['batch']:3}: sum err {e['sum_error']:+.0%}"
                f"  whole {e['whole_ms']:7.2f} ms"
                f" (spread {e.get('whole_spread', 0.0):.0%})"
                f"  whole drift {wd}  ({e['how']})"
            )

    holdout_sum, repeat_sum, whole_drifts = [], [], []
    for data in checks:
        for e in data["batches"]:
            if e["how"] == "interpolated":
                holdout_sum.append(abs(e["sum_error"]))
            else:
                repeat_sum.append(abs(e["sum_error"]))
            if e.get("whole_drift") is not None:
                whole_drifts.append(abs(e["whole_drift"]))

    max_holdout = max(holdout_sum, default=0.0)
    max_repeat = max(repeat_sum, default=0.0)
    max_whole_drift = max(whole_drifts, default=0.0)
    passed = max_holdout <= HOLDOUT_LIMIT and max_repeat <= HOLDOUT_LIMIT

    report = {
        "calib_version": CALIB_VERSION,
        "label": label,
        "setup": checks[0]["setup"],
        "calibration_batches": CAL_BATCHES,
        "checked_batches": REPEAT_BATCHES,
        "checks": checks,
        "summary": {
            "max_abs_holdout_sum_error": max_holdout,
            "max_abs_repeat_sum_error": max_repeat,
            "max_abs_whole_drift_calibrated": max_whole_drift,
            "timing_stability": "ok" if max_whole_drift <= HOLDOUT_LIMIT else "unstable",
            "op_sum_claim_passed": passed,
            "whole_block_prediction": "not claimed; measured only",
        },
    }

    tmp = report_path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
        os.replace(tmp, report_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

    print(
        f"max holdout op-sum error {max_holdout:.1%}; "
        f"max calibrated op-sum drift {max_repeat:.1%}; "
        f"max whole-block drift {max_whole_drift:.1%}"
    )
    if passed:
        print(
            f"OP-SUM CLAIM PASS: within {max_holdout:.0%} at unmeasured batches "
            f"{[b for b in REPEAT_BATCHES if b not in CAL_BATCHES]} "
            "across three fresh processes."
        )
    else:
        print("OP-SUM CLAIM FAIL: do not claim prediction accuracy on this setup.")
    print("Whole-block prediction not claimed; whole-block time is a direct measurement.")
    print(f"Wrote {report_path}")
    return report


def run_selftest():
    # 1. in-process smoke: pure shape counting, no tensors
    counts = count(1, 64, 128, 4)
    expected = [
        "0:norm", "1:matmul", "2:silu", "3:matmul",
        "4:mul", "5:matmul", "6:add",
    ]
    if list(counts.keys()) != expected:
        sys.exit(f"smoke: keys {list(counts.keys())} != {expected}")
    total_flops = sum(v["flops"] for v in counts.values())
    if total_flops != 50112:
        sys.exit(f"smoke: total flops {total_flops} != 50112")
    print(f"smoke ok: {len(counts)} ops, total flops {total_flops}")

    # 2. small-size calibrate/3-check flow to verify machinery end-to-end
    env = os.environ.copy()
    env["H"] = "512"
    env["I"] = "1024"
    report = _flow(
        "selftest_calib.json", "selftest_report.json", env, "selftest", print_children=False
    )
    if not report["summary"]["op_sum_claim_passed"]:
        sys.exit("selftest: claim did not pass at small size (may be noise; retry)")
    print("selftest ok")


def run_validate():
    report = _flow(CALIB_FILE, REPORT_FILE, os.environ.copy(), "validate")
    sys.exit(0 if report["summary"]["op_sum_claim_passed"] else 1)


if __name__ == "__main__":
    mode, batches, as_json = parse_args(sys.argv[1:])
    if mode == "selftest":
        run_selftest()
        sys.exit(0)
    if mode == "validate":
        run_validate()

    H = int(os.environ.get("H", DEFAULT_H))
    I = int(os.environ.get("I", DEFAULT_I))
    if H <= 0 or I <= 0:
        sys.exit("H and I must be positive integers")

    dtype_name = os.environ.get("DTYPE", "float32")
    if dtype_name not in ALLOWED_DTYPES:
        sys.exit(f"DTYPE must be one of {ALLOWED_DTYPES}, got {dtype_name}")
    dtype = getattr(torch, dtype_name)
    itemsize = torch.tensor([], dtype=dtype).element_size()

    torch.manual_seed(0)
    torch.set_num_threads(1)

    def random(*shape):
        return torch.rand(shape, dtype=dtype, device=DEVICE)

    shared = os.environ.get("SHARED") == "1"
    if shared:
        buf = random(H, I) * 0.001
        w = {"gate": buf, "up": buf, "down": buf.T}
    else:
        w = {
            "gate": random(H, I) * 0.001,
            "up": random(H, I) * 0.001,
            "down": random(I, H) * 0.001,
        }

    device_name = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    setup = (
        f"device={device_name} cpu={cpu_model()} "
        f"platform={platform.system()} {platform.machine()} "
        f"torch={torch.__version__} numpy={np.__version__} "
        f"threads=1 H={H} I={I} dtype={dtype_name} shared={shared}"
    )

    saved_ops, saved_whole, ns = {}, {}, []
    if mode == "check":
        try:
            saved_ops, saved_whole = load_calibration(CALIB_FILE, expected_setup=setup)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            sys.exit(str(e))
        ns = sorted(saved_ops)

    results = []
    if not as_json:
        print(device_name, f"H={H} I={I} {dtype_name}", f"torch={torch.__version__}")

    for b in batches:
        x = random(b, H)
        passes = [timed(x, w) for _ in range(3)]
        out = passes[0][0]
        keys = list(passes[0][1].keys())
        times = {k: sorted(p[1][k] for p in passes)[1] for k in keys}
        sums = [sum(p[1].values()) for p in passes]

        counts = count(b, H, I, itemsize)
        if set(counts) != set(keys):
            sys.exit("operation key mismatch between count and timed paths")
        total = sum(times.values())
        total_flops = sum(counts[k]["flops"] for k in keys)
        total_bytes = sum(counts[k]["bytes"] for k in keys)

        whole_stats = measure_stats(lambda: ffn(x, w))
        whole = whole_stats["median"]

        tol = 1e-5 if dtype == torch.float32 else 1e-2
        if not torch.allclose(out, ffn(x, w), rtol=tol, atol=tol):
            sys.exit(f"batch {b}: timed output != plain output")

        per_op = []
        for k in keys:
            t = times[k]
            fl = counts[k]["flops"]
            by = counts[k]["bytes"]
            per_op.append({
                "key": k,
                "ms": t * 1e3,
                "flops": fl,
                "bytes": by,
                "gflops": fl / t / 1e9 if t > 0 else None,
                "gbps": by / t / 1e9 if t > 0 else None,
                "intensity": fl / by if by else None,
            })

        entry = {
            "batch": b,
            "how": "calibrated size" if b in saved_ops else "interpolated",
            "sum_ms": total * 1e3,
            "whole_ms": whole * 1e3,
            "whole_min_ms": whole_stats["min"] * 1e3,
            "whole_max_ms": whole_stats["max"] * 1e3,
            "whole_spread": (
                (whole_stats["max"] - whole_stats["min"]) / whole
                if whole > 0 else 0.0
            ),
            "whole_n": whole_stats["n"],
            "total_flops": total_flops,
            "total_logical_bytes": total_bytes,
            "achieved_gflops": total_flops / total / 1e9 if total > 0 else None,
            "achieved_gbps": total_bytes / total / 1e9 if total > 0 else None,
            "spread": (max(sums) - min(sums)) / total if total > 0 else 0.0,
            "per_op": per_op,
            "sum_error": None,
            "whole_drift": None,
        }

        if mode == "calibrate":
            saved_ops[b] = times
            saved_whole[b] = whole
            if not as_json:
                print(
                    f"batch {b:3}: sum of ops {total*1e3:8.2f} ms  "
                    f"whole block {whole*1e3:8.2f} ms "
                    f"(spread {entry['whole_spread']:4.0%})  "
                    f"op spread {entry['spread']:4.0%}"
                )
        else:
            if not ns[0] <= b <= ns[-1]:
                sys.exit(f"batch {b} is outside calibrated range {ns[0]}..{ns[-1]}")
            for n in ns:
                if set(keys) != set(saved_ops[n]):
                    sys.exit("calibration operation keys differ from current block keys")
            pred_sum = sum(
                float(np.interp(b, ns, [saved_ops[n][k] for n in ns])) for k in keys
            )
            entry["sum_pred_ms"] = pred_sum * 1e3
            entry["sum_error"] = pred_sum / total - 1
            if b in saved_whole:
                entry["whole_drift"] = whole / saved_whole[b] - 1
            if not as_json:
                wd = f"{entry['whole_drift']:+.0%}" if entry["whole_drift"] is not None else "n/a"
                print(
                    f"batch {b:3}: sum of ops {total*1e3:8.2f} ms  "
                    f"whole block {whole*1e3:8.2f} ms "
                    f"(spread {entry['whole_spread']:4.0%})  "
                    f"sum err {entry['sum_error']:+.0%}  "
                    f"whole drift {wd}  ({entry['how']})"
                )
        results.append(entry)

    if mode == "calibrate":
        doc = {
            "calib_version": CALIB_VERSION,
            "setup": setup,
            "calibration_batches": sorted(saved_ops),
            "ops": {str(k): v for k, v in saved_ops.items()},
            "whole": {str(k): v for k, v in saved_whole.items()},
        }
        tmp = CALIB_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, sort_keys=True)
        os.replace(tmp, CALIB_FILE)
        if not as_json:
            print(f"Wrote {CALIB_FILE}")
    elif as_json:
        print(json.dumps({
            "mode": "check",
            "calib_version": CALIB_VERSION,
            "setup": setup,
            "batches": results,
        }, sort_keys=True))