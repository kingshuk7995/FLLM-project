"""Build slides.pdf and router_training.pdf, then split slides.tex into one PDF per speaker.

Each speaker deck holds that speaker's frames from slides.tex unchanged, with the slide numbers of the full deck.
Output: slides.pdf, router_training.pdf and speaker_<n>/slides.pdf. Build files go to a temporary folder. Needs xelatex.

    python build_speaker_decks.py
"""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# TinyTeX may come first on PATH but lacks pgfplots; prefer MiKTeX's xelatex when it is installed
MIKTEX = Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64/xelatex.exe"
XELATEX = str(MIKTEX) if MIKTEX.exists() else "xelatex"
# MiKTeX fails to find its PDF driver if a PATH entry is a file rather than a folder
ENV = {
    **os.environ,
    "PATH": os.pathsep.join(p for p in os.environ.get("PATH", "").split(os.pathsep) if p and Path(p).is_dir()),
}

# 1-based frame numbers of slides.tex, inclusive (see SPEAKERS.md)
SPEAKERS = {1: (1, 4), 2: (5, 9), 3: (10, 19)}
N_FRAMES = 19


def split_frames(tex: str) -> tuple[str, list[str]]:
    head, body = tex.split("\\begin{document}", 1)
    body = body.rsplit("\\end{document}", 1)[0]
    # a frame ends at \end{frame}, plus the closing brace of a group around it (the title frame)
    ends = [m.end() for m in re.finditer(r"\\end\{frame\}[ \t]*\n(?:\}[ \t]*\n)?", body)]
    starts = [0, *ends[:-1]]
    return head, [body[s:e] for s, e in zip(starts, ends)]


def xelatex(tmp: str, name: str) -> Path:
    for _ in range(2):
        r = subprocess.run(
            [XELATEX, "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
            cwd=tmp,
            env=ENV,
            capture_output=True,
            text=True,
            errors="replace",
        )
        if r.returncode != 0:
            raise SystemExit(f"xelatex failed on {name}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return Path(tmp) / f"{name}.pdf"


def main() -> None:
    tex = (HERE / "slides.tex").read_text(encoding="utf-8")
    head, frames = split_frames(tex)
    assert len(frames) == N_FRAMES, f"expected {N_FRAMES} frames in slides.tex, found {len(frames)}; update SPEAKERS"
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "slides.tex").write_text(tex, encoding="utf-8")
        shutil.copy(xelatex(tmp, "slides"), HERE / "slides.pdf")
        print(f"full deck: {N_FRAMES} slides -> {HERE / 'slides.pdf'}")
        shutil.copy(HERE / "router_training.tex", tmp)
        shutil.copy(xelatex(tmp, "router_training"), HERE / "router_training.pdf")
        print(f"notes -> {HERE / 'router_training.pdf'}")
        for n, (first, last) in SPEAKERS.items():
            name = f"speaker_{n}"
            (Path(tmp) / f"{name}.tex").write_text(
                head
                + "\\begin{document}\n"
                + f"\\setcounter{{framenumber}}{{{first - 1}}}\n"
                + "".join(frames[first - 1 : last])
                + "\n\\end{document}\n",
                encoding="utf-8",
            )
            out = HERE / name
            out.mkdir(exist_ok=True)
            shutil.copy(xelatex(tmp, name), out / "slides.pdf")
            print(f"{name}: slides {first}-{last} -> {out / 'slides.pdf'}")


if __name__ == "__main__":
    main()
