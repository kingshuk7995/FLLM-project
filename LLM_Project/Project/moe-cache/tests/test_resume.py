"""Carrying an attached Kaggle output forward into the working data dir."""

import json
import os
import stat

from moecache.pipeline import carry_forward, find_inputs


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def row(name):
    return json.dumps(dict(problem_id=name, sample=0, file=f"{name}.npz")) + "\n"


def old_run(root):
    d = os.path.join(root, "notebooks", "me", "moecache", "data")
    put(os.path.join(d, "gen", "eval", "a__s0.json"), "old")
    put(os.path.join(d, "traces", "eval", "a__s0.npz"), "trace")
    put(os.path.join(d, "traces", "eval", "index.jsonl"), row("a__s0"))
    return d


def test_finds_nested_input_and_ignores_others(tmp_path):
    root = str(tmp_path)
    d = old_run(root)
    put(os.path.join(root, "moecache", "code", "data", "splits.json"), "{}")  # bundled code, not an output
    put(os.path.join(root, "report", "data", "gen", "abc.json"), "{}")  # the original report's layout
    assert find_inputs(root) == [d]


def test_copies_merges_and_keeps_newer_files(tmp_path):
    src = old_run(str(tmp_path / "in"))
    data = str(tmp_path / "work")
    put(os.path.join(data, "gen", "eval", "a__s0.json"), "new")
    put(os.path.join(data, "traces", "eval", "index.jsonl"), row("b__s0"))
    carry_forward([src], data)
    assert open(os.path.join(data, "gen", "eval", "a__s0.json")).read() == "new"
    assert os.path.exists(os.path.join(data, "traces", "eval", "a__s0.npz"))
    files = [json.loads(x)["file"] for x in open(os.path.join(data, "traces", "eval", "index.jsonl"))]
    assert files == ["b__s0.npz", "a__s0.npz"]


def test_second_carry_adds_nothing(tmp_path):
    src = old_run(str(tmp_path / "in"))
    data = str(tmp_path / "work")
    assert carry_forward([src], data) > 0
    assert carry_forward([src], data) == 0
    assert len(open(os.path.join(data, "traces", "eval", "index.jsonl")).readlines()) == 1


def test_copies_of_read_only_inputs_stay_writable(tmp_path):
    src = old_run(str(tmp_path / "in"))
    p = os.path.join(src, "gen", "eval", "a__s0.json")
    os.chmod(p, stat.S_IREAD)
    data = str(tmp_path / "work")
    carry_forward([src], data)
    with open(os.path.join(data, "gen", "eval", "a__s0.json"), "a") as f:
        f.write("x")
    os.chmod(p, stat.S_IWRITE)
