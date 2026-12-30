"""One model block in ordinary Python; run it, count it, time it, predict op-sum.

PyTorch, GPU if present, else CPU.

usage:
  python3 blocks_torch.py validate
  python3 blocks_torch.py calibrate 1 8 48
  python3 blocks_torch.py check 8 12 24
  python3 blocks_torch.py check --json 8 12 24

Options via environment:
  H, I        layer sizes (default 8192, 28672)
  DTYPE       float32, float16, bfloat16 (default float32)
  SHARED=1    one shared weight buffer (less memory, less realistic)

`validate` deletes torch_calib.json, runs calibrate on [1, 8, 48], runs three
fresh `check` processes on [8, 12, 24], applies the 10% rule, writes report.json.

Claim: predicts the sum of per-op times at unmeasured batch sizes on the same
setup. Whole-block time is measured, not predicted.
"""
import os, sys, json, platform, time, subprocess, math

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch

CALIB_VERSION = 2
CALIB_FILE = "torch_calib.json"
REPORT_FILE = "report.json"
CAL_BATCHES = [1, 8, 48]
REPEAT_BATCHES = [8, 12, 24]
HOLDOUT_LIMIT = 0.10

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


def measure(f, seconds=0.3, least=7):
    f(); f(); sync()
    t, spent = [], 0.0
    while len(t) < least or (spent < seconds and len(t) < 1000):
        s = time.perf_counter()
        f()
        sync()
        dt = time.perf_counter() - s
        t.append(dt)
        spent += dt
    return sorted(t)[len(t) // 2]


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
    """Shapes only: records FLOPs and logical bytes per operation."""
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
        sys.exit("usage: blocks_torch.py validate | calibrate b... | check [--json] b...")
    mode = argv[0]
    as_json = "--json" in argv
    nums = [int(a) for a in argv[1:] if not a.startswith("--")]
    return mode, nums, as_json


def run_validate():
    env = os.environ.copy()
    if os.path.exists(CALIB_FILE):
        os.remove(CALIB_FILE)

    print("== calibrate", " ".join(map(str, CAL_BATCHES)), "==")
    cp = subprocess.run(
        [sys.executable, __file__, "calibrate", *map(str, CAL_BATCHES)],
        env=env, text=True, capture_output=True,
    )
    if cp.returncode != 0:
        sys.stderr.write(cp.stderr)
        sys.exit("calibrate failed")
    print(cp.stdout.strip())

    checks = []
    for i in range(1, 4):
        cp = subprocess.run(
            [sys.executable, __file__, "check", "--json", *map(str, REPEAT_BATCHES)],
            env=env, text=True, capture_output=True,
        )
        if cp.returncode != 0:
            sys.stderr.write(cp.stderr)
            sys.exit(f"check {i} failed")
        line = [ln for ln in cp.stdout.splitlines() if ln.strip()][-1]
        data = json.loads(line)
        checks.append(data)
        print(f"== check {i} ==")
        for e in data["batches"]:
            wd = f"{e['whole_drift']:+.0%}" if e.get("whole_drift") is not None else "n/a"
            print(
                f"  batch {e['batch']:3}: sum err {e['sum_error']:+.0%}"
                f"  whole {e['whole_ms']:7.2f} ms  whole drift {wd}  ({e['how']})"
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
        "setup": checks[0]["setup"],
        "calibration_batches": CAL_BATCHES,
        "checked_batches": REPEAT_BATCHES,
        "checks": checks,
        "summary": {
            "max_abs_holdout_sum_error": max_holdout,
            "max_abs_repeat_sum_error": max_repeat,
            "max_abs_whole_drift_calibrated": max_whole_drift,
            "op_sum_claim_passed": passed,
            "whole_block_prediction": "not claimed; measured only",
        },
    }
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)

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
    print(f"Wrote {REPORT_FILE}")


if __name__ == "__main__":
    mode, batches, as_json = parse_args(sys.argv[1:])
    if mode == "validate":
        run_validate()
        sys.exit(0)

    H = int(os.environ.get("H", 8192))
    I = int(os.environ.get("I", 28672))
    dtype_name = os.environ.get("DTYPE", "float32")
    if not hasattr(torch, dtype_name):
        sys.exit(f"unknown DTYPE: {dtype_name}")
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
        if not os.path.exists(CALIB_FILE):
            sys.exit("no calibration yet: run `calibrate` first")
        doc = json.load(open(CALIB_FILE, encoding="utf-8"))
        if doc.get("calib_version") != CALIB_VERSION:
            sys.exit("old calibration format: delete torch_calib.json and run `calibrate` again")
        if doc.get("setup") != setup:
            sys.exit(f"calibration setup mismatch:\n  saved: {doc.get('setup')}\n  now:   {setup}")
        saved_ops = {int(k): v for k, v in doc["ops"].items()}
        saved_whole = {int(k): v for k, v in doc["whole"].items()}
        ns = sorted(saved_ops)
        if not ns or set(ns) != set(saved_whole):
            sys.exit("calibration file incomplete")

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
        whole = measure(lambda: ffn(x, w))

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
                    f"whole block {whole*1e3:8.2f} ms  "
                    f"spread {entry['spread']:4.0%}"
                )
        else:
            if not ns[0] <= b <= ns[-1]:
                sys.exit(f"batch {b} is outside calibrated range {ns[0]}..{ns[-1]}")
            if set(keys) != set(saved_ops[ns[0]]):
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
                    f"whole block {whole*1e3:8.2f} ms  "
                    f"sum err {entry['sum_error']:+.0%}  "
                    f"whole drift {wd}  ({entry['how']})"
                )
        results.append(entry)

    if mode == "calibrate":
        doc = {
            "calib_version": CALIB_VERSION,
            "setup": setup,
            "ops": {str(k): v for k, v in saved_ops.items()},
            "whole": {str(k): v for k, v in saved_whole.items()},
        }
        with open(CALIB_FILE, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, sort_keys=True)
        if not as_json:
            print(f"Wrote {CALIB_FILE}")
    elif as_json:
        print(json.dumps({
            "mode": "check",
            "calib_version": CALIB_VERSION,
            "setup": setup,
            "batches": results,
        }, sort_keys=True))