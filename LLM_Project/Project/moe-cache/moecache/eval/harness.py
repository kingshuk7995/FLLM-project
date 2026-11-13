"""LiveCodeBench grading through vendor/grade.py, scored on the private tests like the original report."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..common import LCB_DATASET
from ..vendor.grade import grade_answer


class Problems:
    def __init__(self):
        from datasets import load_dataset

        self.ds = load_dataset(LCB_DATASET, split="train")
        self.by_id = {q: i for i, q in enumerate(self.ds["question_id"])}

    def row(self, question_id):
        return self.ds[self.by_id[question_id]]


def grade(problems: Problems, question_id, answer, timeout=6.0, which="private"):
    """Grade one answer. 'private' matches the original report; 'all' (public + private) is LCB's definition."""
    return grade_answer(answer, problems.row(question_id), timeout=timeout, which=which)


class Graders:
    """Grades in background threads while generation runs (two by default, as in the original pipeline)."""

    def __init__(self, problems: Problems, workers=2, timeout=6.0, which="private"):
        self.p, self.timeout, self.which = problems, timeout, which
        self.pool = ThreadPoolExecutor(workers)

    def submit(self, question_id, answer, on_done):
        def job():
            try:
                on_done(grade(self.p, question_id, answer, self.timeout, self.which))
            except Exception as ex:  # one bad answer must not stop the run
                on_done(dict(verdict="error", error=f"{type(ex).__name__}: {ex}"))

        return self.pool.submit(job)

    def close(self):
        self.pool.shutdown(wait=True)
