"""Download the output of every version of some Kaggle notebooks, with the Kaggle CLI.

    python tools/fetch_kaggle_outputs.py kingshukpatra/ablation-run          # token in ~/.kaggle/access_token
    $env:KAGGLE_API_TOKEN = "$HOME/.kaggle/other.token"                # another account: a file, or the token
    python tools/fetch_kaggle_outputs.py otheruser/some-notebook

Each version lands in <dest>/<owner>/<slug>/v<N>/. The default dest is $MOECACHE_WORK/kaggle_outputs, i.e.
../../moecache-local/kaggle_outputs next to the Project folder: a full output is about 1 GB, mostly the copied input
traces, which is too big for the repository. --skip-copies leaves out those copies (traces/ and code/) and keeps
everything the run itself wrote: router.pt, metrics.json, predictor_round.pt, configs.

The Kaggle CLI cannot list a notebook's versions, so this asks for v1, v2, ... until one does not exist. A version
that is still running, or was saved without running, has no output yet: it is reported and tried again next time.
Finished downloads get a .complete marker and are skipped on later runs.

The token is read from the environment by the Kaggle CLI only; this script never prints or stores it.
"""

import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("MOECACHE_WORK", os.path.normpath(os.path.join(ROOT, "..", "..", "moecache-local")))
SKIP_COPIES = r"^(?!(?:.*/)?(?:traces|code)/)"  # file names not under a traces/ or code/ folder
MAX_VERSIONS = 50


def kaggle_cli():
    exe = shutil.which("kaggle")
    candidates = [[exe]] if exe else []
    if shutil.which("uvx"):  # some kaggle releases miss their `six` dependency
        candidates.append(["uvx", "--from", "kaggle", "--with", "six", "kaggle"])
    for cli in candidates:
        r = subprocess.run(cli + ["--version"], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            return cli
        print(f"{' '.join(cli)} does not start: {(r.stdout + r.stderr).strip().splitlines()[-1:]}")
    sys.exit("no working Kaggle CLI: `pip install kaggle six`, or install uv so `uvx kaggle` can be used")


def n_files(folder):
    return sum(len([f for f in files if f != ".complete"]) for _, _, files in os.walk(folder))


def fetch_all(cli, kernel, dest, pattern):
    owner, slug = kernel.split("/")[:2]
    for v in range(1, MAX_VERSIONS + 1):
        out = os.path.join(dest, owner, slug, f"v{v}")
        if os.path.exists(os.path.join(out, ".complete")):
            print(f"{kernel} v{v}: already downloaded ({n_files(out)} files)")
            continue
        print(f"{kernel} v{v}: downloading to {out}", flush=True)
        cmd = cli + ["kernels", "output", f"{kernel}/{v}", "-p", out, "-o"]
        if pattern:
            cmd += ["--file-pattern", pattern]
        r = subprocess.run(cmd, check=False)
        if r.returncode != 0:
            if os.path.isdir(out) and n_files(out) == 0:
                shutil.rmtree(out)
            if v == 1:
                print(f"{kernel}: no version 1. Check the slug (from the notebook's URL) and that the token belongs to")
                print("  the account that owns the notebook.")
            else:
                print(f"{kernel}: {v - 1} version(s); v{v} does not exist")
            return
        if n_files(out) == 0:
            shutil.rmtree(out, ignore_errors=True)
            print(f"{kernel} v{v}: no output (still running, failed, or saved without running); will retry next time")
            continue
        open(os.path.join(out, ".complete"), "w").close()
        print(f"{kernel} v{v}: {n_files(out)} files")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kernels", nargs="+", help="owner/notebook-slug, as in the notebook's URL")
    ap.add_argument("--dest", default=os.path.join(WORK, "kaggle_outputs"))
    ap.add_argument("--skip-copies", action="store_true", help="leave out traces/ and code/ (copies of the inputs)")
    a = ap.parse_args()
    token_files = ("access_token", "access_token.txt", "kaggle.json")  # where the Kaggle CLI looks by default
    if not os.environ.get("KAGGLE_API_TOKEN") and not any(
        os.path.exists(os.path.expanduser(f"~/.kaggle/{f}")) for f in token_files
    ):
        sys.exit(
            "no Kaggle token: put it in ~/.kaggle/access_token, or set KAGGLE_API_TOKEN to it or to a file holding it"
        )
    cli = kaggle_cli()
    for kernel in a.kernels:
        if kernel.count("/") != 1:
            sys.exit(f"{kernel!r}: expected owner/notebook-slug")
        fetch_all(cli, kernel, a.dest, SKIP_COPIES if a.skip_copies else None)
    print("\nmetrics.json files found:")
    for dp, _, files in os.walk(a.dest):
        if "metrics.json" in files:
            print("  " + os.path.join(dp, "metrics.json"))


if __name__ == "__main__":
    main()
