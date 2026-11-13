"""Fetch, check and pack the checkpoints that are not in git/zip: model weights and recorded routing traces.
    python checkpoints.py list                        # the archives, their sizes, and whether each is installed
    python checkpoints.py fetch                       # download every archive from Google Drive and unpack it
    python checkpoints.py fetch --only routers        # just some archives (names as shown by `list`)
    python checkpoints.py fetch --from DIR            # unpack archives already downloaded by hand into DIR
    python checkpoints.py check                       # verify every installed file (size and CRC-32)
    python checkpoints.py clean [--archives]          # delete installed files that `fetch` can restore exactly
    python checkpoints.py pack                        # rebuild checkpoints/ from the files in place

The runs behind these files took 50-60 GPU hours, so they are shared instead of recomputed. Each archive unpacks to
the exact paths the code reads (`moe-cache/kaggle/data/...`, `moe_offload/kaggle/lcb_results/trace/`, and the local
work directory `$MOECACHE_WORK`, by default `../moecache-local` next to this folder). checkpoints/manifest.json is
kept in git: it lists every file of every archive with its size and CRC-32, and each archive's SHA-256, so a
download is verified before anything is unpacked.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import posixpath
import shutil
import sys
import zipfile
import zlib
from pathlib import Path

# Google Drive folder with the contents of checkpoints/ (the .zip files and manifest.json).
DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1QZJ41eS-UGuFkBxsnOjpMhZovCvjCqcR?usp=sharing"

PROJECT = Path(__file__).resolve().parent
BUNDLE = PROJECT / "checkpoints"
MANIFEST = BUNDLE / "manifest.json"
DEFAULT_WORK = Path(os.environ.get("MOECACHE_WORK", PROJECT.parent / "moecache-local"))
CHUNK = 1 << 20

# Each archive: where it unpacks ("repo" = this folder, "work" = $MOECACHE_WORK), which files it holds (globs
# relative to that root), and files that are byte-identical copies of another file in the archive (stored once).
GROUPS = [
    dict(
        name="routers",
        dest="repo",
        patterns=[
            "moe-cache/kaggle/data/predictor.pt",
            "moe-cache/kaggle/data/router/ours/*.pt",
            "moe-cache/kaggle/data/routers/*/*.pt",
        ],
        copies=[
            ("moe-cache/kaggle/data/router/ours/router.pt", "moe-cache/kaggle/data/routers/ours_400/router.pt"),
            (
                "moe-cache/kaggle/data/router/ours/predictor_round.pt",
                "moe-cache/kaggle/data/routers/ours_400/predictor_round.pt",
            ),
        ],
        about="Phase 2 lookahead predictor; the trained routers of the main run (router/ours) with their refit "
        "predictor; and every router checkpoint rescored on the dev set (routers/<run>_<step>: the six ablation "
        "runs and the main run at step 400).",
        used_by="tools/eval_ours_ollama.py (patches the routers into the GGUF), tools/eval_dev_routers.py "
        "--data kaggle/data, the Phase 5 configurations, tools/report_data.py",
    ),
    dict(
        name="traces_eval",
        dest="repo",
        patterns=["moe-cache/kaggle/data/traces/eval/*.npz"],
        about="Routing traces of the original model on the 65 eval problems (4 samples each, 260 answers): the "
        "top-8 experts of every token and layer, top-32 router logits, compressed router inputs.",
        used_by="tools/gate1.py (Gate 1), pipeline phase2 (Gate 2), the original side of the final comparison, "
        "tools/export_demo_data.py, tools/report_data.py",
    ),
    dict(
        name="traces_dev",
        dest="repo",
        patterns=["moe-cache/kaggle/data/traces/dev/*.npz"],
        about="Routing traces of the original model on the 65 dev problems (2 samples each), with the stored "
        "teacher distributions (top-64 log-probs).",
        used_by="router training's dev metrics, tools/eval_dev_routers.py (ablation rescoring), Phase 3 calibration",
    ),
    dict(
        name="traces_train",
        dest="repo",
        patterns=["moe-cache/kaggle/data/traces/train/*.npz"],
        about="Routing traces of the original model on the 65 train problems (1 sample each), with teacher "
        "distributions.",
        used_by="predictor training (pipeline phase2) and router training (moecache.train.train_router)",
    ),
    dict(
        name="trained_eval",
        dest="work",
        patterns=["traces/eval/*", "gen/eval/*", "grade/eval/*", "grade_original/eval/*"],
        about="The final local evaluation of the trained routers in Ollama: their generations (164 answers), "
        "grades and routing traces, plus the local regrade of the original model's answers.",
        used_by="tools/eval_ours_ollama.py compile, tools/report_data.py, tools/export_demo_data.py",
    ),
    dict(
        name="baseline_traces",
        dest="repo",
        patterns=["moe_offload/kaggle/lcb_results/trace/*.npz"],
        about="Routing traces of the first pipeline's baseline run (150 eval problems, original routing, FIFO).",
        used_by="moe-cache/tests/test_sim.py (reproduces the baseline's per-token misses), moe_offload reports",
    ),
    dict(
        name="phase5_smoke",
        dest="repo",
        patterns=["moe-cache/kaggle/data/eval/*/*.npz"],
        about="Routing traces of the Phase 5a smoke test on Kaggle (4 problems x 2 samples, 3 configurations).",
        used_by="moecache.eval.report (kaggle/data/eval/main_table.json and figures)",
    ),
]


# helpers
def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n:.0f} B"
        n /= 1000
    return ""

def root_of(group: dict, a) -> Path:
    return Path(a.root) if group["dest"] == "repo" else Path(a.work)

def file_crc(path: Path) -> int:
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            crc = zlib.crc32(chunk, crc)
    return crc

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()

def intact(path: Path, size: int, crc: int, quick: bool = False) -> bool:
    return path.is_file() and path.stat().st_size == size and (quick or file_crc(path) == crc)

def load_manifest() -> dict:
    if not MANIFEST.exists():
        sys.exit(f"{MANIFEST.relative_to(PROJECT)} is missing; it is part of the repository (git checkout it)")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))

def select(groups: list[dict], only: list[str] | None) -> list[dict]:
    if not only:
        return groups
    names = {g["name"] for g in groups}
    unknown = [n for n in only if n not in names]
    if unknown:
        sys.exit(f"unknown archive(s) {unknown}; choose from {sorted(names)}")
    return [g for g in groups if g["name"] in only]

def safe_target(root: Path, member: str) -> Path:
    # Where an archive member goes; refuses absolute paths and '..' (a damaged or foreign archive).
    p = Path(member)
    if p.is_absolute() or ".." in p.parts:
        sys.exit(f"refusing unsafe path in archive: {member}")
    return root / p


# pack
def cmd_pack(a):
    BUNDLE.mkdir(exist_ok=True)
    out = dict(format=1, created=datetime.date.today().isoformat(), groups=[])
    for g in select(GROUPS, a.only):
        root = root_of(g, a)
        skip = {dst for _, dst in g.get("copies", [])}
        files = sorted(
            {
                p.relative_to(root).as_posix()
                for pat in g["patterns"]
                for p in root.glob(pat)
                if p.is_file() and not p.name.endswith(".tmp")
            }
            - skip
        )
        if not files:
            sys.exit(f"{g['name']}: no files match {g['patterns']} under {root}")
        archive = BUNDLE / f"{g['name']}.zip"
        tmp = archive.with_suffix(".zip.tmp")
        total = sum((root / f).stat().st_size for f in files)
        print(f"{g['name']}: {len(files)} files, {human(total)} -> {archive.relative_to(PROJECT)}", flush=True)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            for f in files:  # fixed timestamps, so the same files always give the same archive and checksum
                info = zipfile.ZipInfo(f, date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o644 << 16
                with open(root / f, "rb") as src, z.open(info, "w", force_zip64=True) as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
            entries = [[i.filename, i.file_size, i.CRC] for i in z.infolist()]
        os.replace(tmp, archive)
        for src, dst in g.get("copies", []):
            if file_sha256(root / src) != file_sha256(root / dst):
                sys.exit(f"{g['name']}: {dst} is listed as a copy of {src} but differs")
        out["groups"].append(
            dict(
                name=g["name"],
                dest=g["dest"],
                archive=archive.name,
                archive_bytes=archive.stat().st_size,
                sha256=file_sha256(archive),
                about=g["about"],
                used_by=g["used_by"],
                files=entries,
                copies=[list(c) for c in g.get("copies", [])],
            )
        )
    if a.only:  # keep the other archives' entries from the existing manifest
        old = {g["name"]: g for g in load_manifest()["groups"]} if MANIFEST.exists() else {}
        new = {g["name"]: g for g in out["groups"]}
        out["groups"] = [new.get(g["name"]) or old[g["name"]] for g in GROUPS if g["name"] in new or g["name"] in old]
    MANIFEST.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    size = sum(g["archive_bytes"] for g in out["groups"])
    print(f"wrote {MANIFEST.relative_to(PROJECT)}: {len(out['groups'])} archives, {human(size)}")
    print("Upload the whole checkpoints/ folder to Google Drive, share it as 'Anyone with the link',")
    print("and put the folder link in DRIVE_FOLDER_URL at the top of checkpoints.py.")

# fetch
def download(groups: list[dict], url: str, into: Path):
    # Download the selected archives from the shared Drive folder into `into` (skipping verified ones)
    try:
        import gdown
    except ImportError:
        sys.exit("fetching from Google Drive needs gdown: pip install gdown  (or download by hand and use --from)")
    into.mkdir(parents=True, exist_ok=True)

    def ready(g):
        return (into / g["archive"]).exists() and file_sha256(into / g["archive"]) == g["sha256"]

    todo = [g for g in groups if not ready(g)]
    if not todo:
        return
    print(f"listing {url}", flush=True)
    try:
        listing = gdown.download_folder(url=url, skip_download=True, quiet=True)  # gdown >= 5.1
    except TypeError:
        listing = None
    if listing is None:  # older gdown: download the whole folder instead
        gdown.download_folder(url=url, output=str(into), quiet=False, remaining_ok=True)
        return
    ids = {Path(f.path).name: f.id for f in listing}
    for g in todo:
        if g["archive"] not in ids:
            sys.exit(f"{g['archive']} is not in the Drive folder {url}")
        print(f"downloading {g['archive']} ({human(g['archive_bytes'])})", flush=True)
        gdown.download(id=ids[g["archive"]], output=str(into / g["archive"]), quiet=False, resume=True)

def unpack(g: dict, archive: Path, root: Path):
    with zipfile.ZipFile(archive) as z:
        members = {i.filename: i for i in z.infolist()}
        done = skipped = 0
        for name, size, crc in g["files"]:
            target = safe_target(root, name)
            if intact(target, size, crc):
                skipped += 1
                continue
            info = members.get(name)
            if info is None:
                sys.exit(f"{archive.name} has no {name}: the archive does not match manifest.json")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            with z.open(info) as src, open(tmp, "wb") as dst:  # zipfile checks the CRC-32 while reading
                shutil.copyfileobj(src, dst, CHUNK)
            os.replace(tmp, target)
            done += 1
    for src, dst in g["copies"]:
        s, d = safe_target(root, src), safe_target(root, dst)
        if not (d.is_file() and d.stat().st_size == s.stat().st_size and file_crc(d) == file_crc(s)):
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, d)
            done += 1
    print(f"  {g['name']}: {done} files written, {skipped} already in place -> {root}", flush=True)

def cmd_fetch(a):
    groups = select(load_manifest()["groups"], a.only)
    if a.from_dir:
        source = Path(a.from_dir)
    else:
        url = a.url or DRIVE_FOLDER_URL
        if not url:
            sys.exit("no Drive folder link: pass --url, or download the folder by hand and use --from DIR")
        source = Path(a.download_dir)
        download(groups, url, source)
    for g in groups:
        archive = source / g["archive"]
        if not archive.exists():
            sys.exit(f"{archive} not found")
        print(f"{g['name']}: verifying {archive.name} ({human(g['archive_bytes'])})", flush=True)
        if file_sha256(archive) != g["sha256"]:
            sys.exit(f"{archive} does not match manifest.json (SHA-256); delete it and download it again")
        unpack(g, archive, root_of(g, a))
        if a.delete_archives:
            archive.unlink()
    print("done. `python checkpoints.py check` verifies everything that is installed.")

# check, list
def status(g: dict, a, quick: bool) -> tuple[int, list[str]]:
    root = root_of(g, a)
    entries = [(n, s, c) for n, s, c in g["files"]]
    by_name = {n: (s, c) for n, s, c in entries}
    entries += [(dst, *by_name[src]) for src, dst in g["copies"]]
    bad = [n for n, s, c in entries if not intact(safe_target(root, n), s, c, quick)]
    return len(entries), bad

def cmd_check(a):
    problems = 0
    for g in select(load_manifest()["groups"], a.only):
        n, bad = status(g, a, a.quick)
        problems += len(bad)
        state = "ok" if not bad else f"{len(bad)} of {n} missing or different"
        print(f"{g['name']:16s} {n:5d} files  {state}", flush=True)
        for name in bad[:5]:
            print(f"    {name}")
        if len(bad) > 5:
            print(f"    ... and {len(bad) - 5} more")
    if problems:
        sys.exit(f"{problems} files missing or different: run `python checkpoints.py fetch` for those archives")
    print("all checked files are in place and intact")

def cmd_clean(a):
    """Delete installed checkpoint files that are byte-for-byte what manifest.json lists (so `fetch` restores them
    exactly); a file that differs is kept and reported. Files in the work directory (outside this folder) are only
    touched when their archive is named in --only. With --archives, also delete checkpoints/*.zip whose SHA-256
    matches the manifest."""
    removed = freed = 0
    kept = []
    for g in select(load_manifest()["groups"], a.only):
        root = root_of(g, a)
        by_name = {n: (s, c) for n, s, c in g["files"]}
        entries = list(g["files"]) + [(dst, *by_name[src]) for src, dst in g["copies"]]
        if g["dest"] == "work" and not a.only:
            print(f"{g['name']}: files in {root} left alone (outside this folder; name it in --only to clean them)")
            entries = []
        dirs = set()
        for name, size, crc in entries:
            p = safe_target(root, name)
            if not p.exists():
                continue
            if intact(p, size, crc):
                p.unlink()
                removed += 1
                freed += size
                dirs.add(p.parent)
            else:
                kept.append(name)
        for d in sorted(dirs, key=lambda x: len(x.parts), reverse=True):  # folders left empty, deepest first
            while d != root and d.is_dir() and not any(d.iterdir()):
                d.rmdir()
                d = d.parent
        if a.archives:
            z = BUNDLE / g["archive"]
            if z.exists() and file_sha256(z) == g["sha256"]:
                freed += z.stat().st_size
                z.unlink()
                removed += 1
            elif z.exists():
                kept.append(str(z.relative_to(PROJECT)))
        print(f"{g['name']}: cleaned", flush=True)
    print(f"deleted {removed} files, {human(freed)}; `python checkpoints.py fetch` restores them")
    if kept:
        print(f"kept {len(kept)} files that differ from manifest.json (not restorable by fetch):")
        for name in kept[:10]:
            print(f"    {name}")

def cmd_list(a):
    m = load_manifest()
    print(f"{'archive':16s} {'size':>9s} {'files':>6s}  installed  unpacks into")
    for g in m["groups"]:
        n, bad = status(g, a, quick=True)
        if g["dest"] == "work":
            where = "$MOECACHE_WORK"
        else:
            where = posixpath.commonpath([posixpath.dirname(f[0]) for f in g["files"]]) + "/"
        installed = "yes" if not bad else ("no" if len(bad) == n else "partly")
        print(f"{g['name']:16s} {human(g['archive_bytes']):>9s} {n:6d}  {installed:9s}  {where}")
    total = sum(g["archive_bytes"] for g in m["groups"])
    print(f"{'total':16s} {human(total):>9s}")
    if a.verbose:
        for g in m["groups"]:
            print(f"\n{g['name']}: {g['about']}\n  used by: {g['used_by']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", default=str(PROJECT), help="repository folder to install into (default: this one)")
    ap.add_argument(
        "--work", default=str(DEFAULT_WORK), help="work directory (default: $MOECACHE_WORK or ../moecache-local)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="show the archives and whether they are installed")
    p.add_argument("-v", "--verbose", action="store_true", help="also say what each archive is for")
    p = sub.add_parser("fetch", help="download (or take from --from), verify and unpack archives")
    p.add_argument("--only", nargs="+", metavar="NAME")
    p.add_argument("--url", help="Google Drive folder link (default: DRIVE_FOLDER_URL in this file)")
    p.add_argument("--from", dest="from_dir", metavar="DIR", help="folder with archives downloaded by hand")
    p.add_argument("--download-dir", default=str(BUNDLE), help="where downloads go (default: checkpoints/)")
    p.add_argument("--delete-archives", action="store_true", help="delete each archive once it is unpacked")
    p = sub.add_parser("check", help="verify installed files against manifest.json")
    p.add_argument("--only", nargs="+", metavar="NAME")
    p.add_argument("--quick", action="store_true", help="sizes only, no CRC")
    p = sub.add_parser("clean", help="delete installed files that fetch can restore exactly")
    p.add_argument("--only", nargs="+", metavar="NAME")
    p.add_argument("--archives", action="store_true", help="also delete checkpoints/*.zip that match the manifest")
    p = sub.add_parser("pack", help="(authors) build checkpoints/*.zip and manifest.json from the files in place")
    p.add_argument("--only", nargs="+", metavar="NAME")
    a = ap.parse_args()
    dict(list=cmd_list, fetch=cmd_fetch, check=cmd_check, clean=cmd_clean, pack=cmd_pack)[a.cmd](a)

if __name__ == "__main__":
    main()