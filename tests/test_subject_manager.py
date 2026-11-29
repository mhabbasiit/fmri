"""Tests of the subject queue helpers in subject_manager.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from subject_manager import add_subject_to_queue, remove_subject_from_queue  # noqa: E402


def read_queue(path):
    return path.read_text().split()


def test_add_subject_adds_prefix_and_position(tmp_path):
    queue = tmp_path / "subjects.txt"
    add_subject_to_queue("01", str(queue))
    add_subject_to_queue("sub-02", str(queue))
    add_subject_to_queue("03", str(queue), position="start")
    assert read_queue(queue) == ["sub-03", "sub-01", "sub-02"]


def test_add_existing_subject_is_not_duplicated(tmp_path):
    queue = tmp_path / "subjects.txt"
    add_subject_to_queue("01", str(queue))
    add_subject_to_queue("sub-01", str(queue))
    assert read_queue(queue) == ["sub-01"]


def test_remove_subject(tmp_path):
    queue = tmp_path / "subjects.txt"
    queue.write_text("sub-01\nsub-02\n")
    remove_subject_from_queue("01", str(queue))
    assert read_queue(queue) == ["sub-02"]
    remove_subject_from_queue("sub-99", str(queue))
    assert read_queue(queue) == ["sub-02"]
