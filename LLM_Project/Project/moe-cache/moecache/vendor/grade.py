"""Grade generated LiveCodeBench answers against the problem's test cases (LCB-style pass@1).

  python grade.py results/<run>            -> results/<run>/item_XXX.grade.json for every item

* Code = the last ```python block of the final answer (after the thinking channel), as in LiveCodeBench.
* Tests: `private_test_cases` (base64 -> zlib -> pickled str of JSON, decoded *without* unpickling)
  plus `public_test_cases`.  The headline score is pass@1 on all tests (LCB definition); private-only
  results are reported too.
* stdin problems: run the program, compare stripped output lines (Decimal fallback per token).
  functional (LeetCode) problems: call Solution().<func_name>(*json args), compare with == .
* Every test runs in its own `python -I` subprocess in a temp dir with a timeout (default 6 s, as LCB).
  This executes model-written code on this machine without a sandbox (only stdlib is expected).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from decimal import Decimal, InvalidOperation

IMPORTS = (
    "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\n"
    "from heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\n"
    "from statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\n"
    "from io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\n"
    "import string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\n"
    "import math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\n"
    "import io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"
)

# Runs one test.  Executes the solution in a thread with a large stack (Windows' default 1 MB main-thread
# stack would crash deep recursion that LCB's Linux runners allow).
HARNESS = r"""
import sys, json, threading, io
mode, code_path = sys.argv[1], sys.argv[2]
src = open(code_path, encoding="utf-8").read()
result = {}
def run():
    try:
        if mode == "stdin":
            g = {"__name__": "__main__"}
            try:
                exec(compile(src, "solution.py", "exec"), g)
            except SystemExit:
                pass
            sys.stdout.flush()
        else:
            func_name, case_path = sys.argv[3], sys.argv[4]
            case = json.load(open(case_path, encoding="utf-8"))
            g = {"__name__": "solution"}
            exec(compile(src, "solution.py", "exec"), g)
            args = [json.loads(line) for line in case["input"].split("\n")]
            out = getattr(g["Solution"](), func_name)(*args)
            if isinstance(out, tuple):
                out = list(out)
            exp = json.loads(case["output"])
            result["ok"] = (out == exp)
            if not result["ok"]:
                result["got"] = repr(out)[:300]
    except BaseException as e:
        result["error"] = f"{type(e).__name__}: {e}"[:500]
for mb in (255, 192, 128, 64, 32):
    try:
        threading.stack_size(mb * 1024 * 1024)
        break
    except ValueError:
        pass
t = threading.Thread(target=run)
t.start(); t.join()
if mode != "stdin":
    sys.stdout.write("\n__RESULT__" + json.dumps(result))
elif "error" in result:
    sys.stderr.write("__ERROR__" + result["error"])
    sys.exit(1)
"""


# ------------------------------------------------------------------------------------------- test cases
def _str_from_pickle_bytes(raw: bytes) -> str:
    """Decode a pickle (protocol 2-5) whose only content is one str, without unpickling.
    Accepted opcode stream: PROTO [FRAME] (BINUNICODE | SHORT_BINUNICODE | BINUNICODE8) [MEMOIZE] STOP."""
    i = 0
    if raw[i] != 0x80:
        raise ValueError("not a pickle")
    i += 2  # PROTO n
    if raw[i] == 0x95:  # FRAME <8-byte len>
        i += 9
    op = raw[i]
    if op == ord("X"):  # BINUNICODE <4-byte len>
        n = struct.unpack("<I", raw[i + 1 : i + 5])[0]
        i += 5
    elif op == 0x8C:  # SHORT_BINUNICODE <1-byte len>
        n = raw[i + 1]
        i += 2
    elif op == 0x8D:  # BINUNICODE8 <8-byte len>
        n = struct.unpack("<Q", raw[i + 1 : i + 9])[0]
        i += 9
    else:
        raise ValueError(f"unexpected pickle opcode {op:#x} (expected a single str)")
    s = raw[i : i + n].decode("utf-8")
    i += n
    if i < len(raw) and raw[i] == 0x94:  # MEMOIZE
        i += 1
    if raw[i:] != b".":
        raise ValueError("pickle has more than one object")
    return s


def decode_private(s: str):
    raw = zlib.decompress(base64.b64decode(s.encode("utf-8")))
    try:
        txt = _str_from_pickle_bytes(raw)
    except ValueError:
        txt = raw.decode("utf-8")  # some dumps store plain JSON
    return json.loads(txt)


def load_tests(row):
    pub = json.loads(row["public_test_cases"]) if row["public_test_cases"] else []
    priv = decode_private(row["private_test_cases"]) if row["private_test_cases"] else []
    for t in pub:
        t["src"] = "public"
    for t in priv:
        t["src"] = "private"
    return pub + priv


# ------------------------------------------------------------------------------------------- code extraction
def extract_code(answer: str) -> str | None:
    blocks = re.findall(r"```(?:python|py|Python3?|python3)?[ \t]*\n(.*?)```", answer, flags=re.DOTALL)
    return blocks[-1] if blocks else None


# ------------------------------------------------------------------------------------------- comparison
def _lines(s):
    return [ln.strip() for ln in s.strip().split("\n")]


def _dec(line):
    try:
        return True, [Decimal(x) for x in line.split()]
    except (InvalidOperation, ValueError):
        return False, None


def stdout_matches(pred: str, gt: str) -> bool:
    a, b = _lines(pred), _lines(gt)
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        okx, dx = _dec(x)
        oky, dy = _dec(y)
        if not (okx and oky and dx == dy):
            return False
    return True


# ------------------------------------------------------------------------------------------- runner
def run_tests(
    code: str, tests, func_name: str | None, timeout: float = 6.0, max_timeouts: int = 2, python: str = sys.executable
):
    res = []
    with tempfile.TemporaryDirectory(prefix="lcb_grade_") as td:
        cpath = os.path.join(td, "solution.py")
        hpath = os.path.join(td, "harness.py")
        open(cpath, "w", encoding="utf-8").write(IMPORTS + "\n" + code)
        open(hpath, "w", encoding="utf-8").write(HARNESS)
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
        env["PYTHONIOENCODING"] = "utf-8"
        n_to = 0
        for j, t in enumerate(tests):
            if n_to >= max_timeouts:
                res.append(dict(src=t["src"], verdict="skipped", t=0.0))
                continue
            functional = t.get("testtype") == "functional"
            if functional:
                case = os.path.join(td, "case.json")
                json.dump({"input": t["input"], "output": t["output"]}, open(case, "w", encoding="utf-8"))
                cmd = [python, "-I", hpath, "functional", cpath, func_name, case]
                stdin = ""
            else:
                cmd = [python, "-I", hpath, "stdin", cpath]
                stdin = t["input"]
            t0 = time.time()
            try:
                p = subprocess.run(
                    cmd,
                    input=stdin,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                    cwd=td,
                    env=env,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                n_to += 1
                res.append(dict(src=t["src"], verdict="TLE", t=timeout))
                continue
            dt = time.time() - t0
            if functional:
                m = p.stdout.rsplit("__RESULT__", 1)
                r = json.loads(m[1]) if len(m) == 2 else {"error": (p.stderr or "no result")[-500:]}
                if "error" in r:
                    res.append(dict(src=t["src"], verdict="RE", t=dt, detail=r["error"]))
                else:
                    res.append(dict(src=t["src"], verdict="AC" if r["ok"] else "WA", t=dt, detail=r.get("got", "")))
            else:
                if p.returncode != 0:
                    err = p.stderr.split("__ERROR__")[-1] if "__ERROR__" in p.stderr else p.stderr[-500:]
                    res.append(dict(src=t["src"], verdict="RE", t=dt, detail=err.strip()[-500:]))
                elif stdout_matches(p.stdout, t["output"]):
                    res.append(dict(src=t["src"], verdict="AC", t=dt))
                else:
                    res.append(dict(src=t["src"], verdict="WA", t=dt, detail=p.stdout.strip()[:300]))
    return res


def summarize(res, code_found: bool):
    def part(src):
        rs = [r for r in res if src is None or r["src"] == src]
        n = len(rs)
        ac = sum(r["verdict"] == "AC" for r in rs)
        return dict(total=n, passed=ac, pass_all=bool(code_found and n and ac == n))

    first_bad = next((r for r in res if r["verdict"] != "AC"), None)
    if not code_found:
        verdict = "no code"
    elif first_bad is None:
        verdict = "AC"
    else:
        verdict = first_bad["verdict"] if first_bad["verdict"] != "skipped" else "TLE"
    return dict(
        verdict=verdict,
        all=part(None),
        private=part("private"),
        public=part("public"),
        first_failure=first_bad,
        max_test_time=max((r["t"] for r in res), default=0.0),
    )


def grade_answer(answer_text: str, row, timeout=6.0, which: str = "all"):
    """which: 'all' (public + private, LCB definition) or 'private'."""
    code = extract_code(answer_text or "")
    tests = load_tests(row)
    if which != "all":
        tests = [t for t in tests if t["src"] == which]
    func_name = json.loads(row["metadata"] or "{}").get("func_name")
    res = run_tests(code, tests, func_name, timeout=timeout) if code else []
    if not code:
        res = [dict(src=t["src"], verdict="skipped", t=0.0) for t in tests]
    out = summarize(res, code is not None)
    out["code"] = code
    out["tests"] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--timeout", type=float, default=6.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    from datasets import load_dataset

    ds = load_dataset("drproduck/livecodebench-v6", split="train")
    by_id = {q: i for i, q in enumerate(ds["question_id"])}
    tags = sorted(
        f[:-5] for f in os.listdir(args.run_dir) if f.startswith("item_") and f.endswith(".json") and ".grade" not in f
    )
    n_ok = 0
    for tag in tags:
        gpath = os.path.join(args.run_dir, tag + ".grade.json")
        info = json.load(open(os.path.join(args.run_dir, tag + ".json"), encoding="utf-8"))
        if os.path.exists(gpath) and not args.force:
            g = json.load(open(gpath, encoding="utf-8"))
        else:
            row = ds[by_id[info["question_id"]]]
            t0 = time.time()
            g = grade_answer(info.get("answer_text", ""), row, timeout=args.timeout)
            g["grade_seconds"] = time.time() - t0
            json.dump(g, open(gpath, "w", encoding="utf-8"), indent=1)
        n_ok += g["verdict"] == "AC"
        print(
            f"{tag} {info['question_id']:>10} {info['difficulty']:6s} {g['verdict']:8s} "
            f"all {g['all']['passed']}/{g['all']['total']}  private {g['private']['passed']}/{g['private']['total']}"
        )
    print(f"pass@1 = {n_ok}/{len(tags)}")


if __name__ == "__main__":
    main()
