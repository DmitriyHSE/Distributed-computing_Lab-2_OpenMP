# run_bench.py
import os
import re
import sys
import random
import math
import subprocess

EXE = "convex_hull.exe"
Ns = [10_000, 100_000, 1_000_000, 10_000_000, 100_000_000]
Ps = [1, 2, 4, 8]
REPS = 3
OUT_CSV = "result_hull.txt"

def generate_uniform(N, path):
    rnd = random.Random(42)
    with open(path, "w") as f:
        f.write(f"{N}\n")
        for _ in range(N):
            f.write(f"{rnd.random()*100:.6f} {rnd.random()*100:.6f}\n")

def ensure_input(N, fname):
    if os.path.exists(fname):
        try:
            with open(fname) as f:
                if int(f.readline().strip()) == N:
                    print(f"  reuse {fname}", flush=True)
                    return
        except Exception:
            pass
    print(f"  generating {fname} (N={N}) ...", flush=True)
    generate_uniform(N, fname)

def run_once(input_file, output_file, threads):
    r = subprocess.run(
        [EXE, input_file, output_file, str(threads)],
        capture_output=True, text=True
    )
    return r.stderr

RE_LINE = re.compile(
    r"N=(\d+)\s+threads=(\d+)\s+hull=(\d+)"
    r"\s+sort=([\d.]+)s\s+build=([\d.]+)s\s+total=([\d.]+)s"
)

def parse_stderr(s):
    m = RE_LINE.search(s)
    if not m:
        return None
    return dict(
        N       = int(m.group(1)),
        threads = int(m.group(2)),
        hull    = int(m.group(3)),
        sort    = float(m.group(4)),
        build   = float(m.group(5)),
        total   = float(m.group(6)),
    )

def main():
    if not os.path.exists(EXE):
        print(f"ERROR: {EXE} not found", file=sys.stderr)
        sys.exit(1)
    lines = []
    for N in Ns:
        fname = f"bench_{N}.txt"
        ensure_input(N, fname)
        for p in Ps:
            best = None
            for r in range(REPS):
                rec = parse_stderr(run_once(fname, "hull_bench.txt", p))
                if rec is None:
                    print(f"  FAILED N={N} p={p}", file=sys.stderr)
                    continue
                if best is None or rec['total'] < best['total']:
                    best = rec
            if best:
                line = (f"N={best['N']} threads={best['threads']} hull={best['hull']} "
                        f"sort={best['sort']:.6f}s build={best['build']:.6f}s "
                        f"total={best['total']:.6f}s")
                print(line, flush=True)
                lines.append(line)

    with open(OUT_CSV, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nСохранено {len(lines)} строк в {OUT_CSV}")

if __name__ == "__main__":
    main()