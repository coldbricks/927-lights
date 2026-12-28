"""All the tests, side by side in many processes and at low priority, so the lights and everything else keep running smoothly.

python -m tests                      everything: under two minutes on 24 cores, against half an hour one by one
python -m tests test_level.py        only this. Files, tests, or any pytest expression that names tests
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE, TIMES = Path(__file__).parents[1], Path(tempfile.gettempdir()) / "927_test_times.json"
QUIET = ["-q", "-p", "no:cacheprovider", "--tb=short"]


def part(folder, n):
    """One of the processes: run a pile, and write down how long each test took."""
    import pytest
    took = {}

    class Watch:
        def pytest_runtest_logreport(self, report):
            took[report.nodeid] = took.get(report.nodeid, 0) + report.duration
    end = pytest.main([*QUIET, *json.loads((folder / f"{n}.ids").read_text(encoding="utf8"))], plugins=[Watch()])
    (folder / f"{n}.times").write_text(json.dumps(took), encoding="utf8")
    return end


def main(what):
    start = time.time()
    found = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", *QUIET, *([w if "/" in w or w.startswith("-") else f"tests/{w}" for w in what] or ["tests"])], cwd=HERE, capture_output=True, text=True, encoding="utf8", errors="replace")
    ids = [line.strip() for line in found.stdout.splitlines() if "::" in line and not line.startswith(("ERROR", "FAILED"))]
    if found.returncode or not ids:                                 # an empty list would make pytest run everything, in every process
        print(found.stdout[-3000:] + found.stderr[-1000:])
        return 1
    known = json.loads(TIMES.read_text(encoding="utf8")) if TIMES.exists() else {}
    many = min(int(os.environ.get("TEST_PROCESSES", 0)) or max(os.cpu_count() - 2, 1), len(ids))
    piles, load = [[] for _ in range(many)], [0.0] * many
    for t in sorted(ids, key=lambda t: -known.get(t, 1.0)):         # the longest first, always onto the smallest pile
        k = load.index(min(load))
        piles[k].append(t)
        load[k] += known.get(t, 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp, env = Path(tmp), os.environ | dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        jobs = []
        for n, pile in enumerate(piles):
            (tmp / f"{n}.ids").write_text(json.dumps(pile), encoding="utf8")
            jobs.append(subprocess.Popen([sys.executable, "-m", "tests", "--part", str(tmp), str(n)], cwd=HERE, env=env, stdout=open(tmp / f"{n}.out", "w", encoding="utf8"), stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)))
        ends = [j.wait() for j in jobs]
        text = [(tmp / f"{n}.out").read_text(encoding="utf8", errors="replace") for n in range(many)]
        for n in range(many):
            if (tmp / f"{n}.times").exists():
                known |= json.loads((tmp / f"{n}.times").read_text(encoding="utf8"))
    TIMES.write_text(json.dumps(known), encoding="utf8")
    count = lambda word: sum(int(m) for t in text for m in re.findall(rf"(\d+) {word}", t.strip().splitlines()[-1] if t.strip() else ""))
    for t, end in zip(text, ends):
        if end:
            print(t[t.find("= FAILURES =") if "= FAILURES =" in t else -3000:][:6000])
    print(f"{len(ids)} tests, {count('passed')} passed, {count('failed')} failed, {count('skipped')} skipped, {count('error')} errors, {time.time() - start:.0f} s in {many} processes")
    return int(any(ends))


if __name__ == "__main__":
    sys.exit(part(Path(sys.argv[2]), sys.argv[3]) if sys.argv[1:2] == ["--part"] else main(sys.argv[1:]))
