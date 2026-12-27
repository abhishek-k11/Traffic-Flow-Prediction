import io
import urllib.error

import pytest

from trafficflow import download


def replies(monkeypatch, *answers):
    """Each request gets the next answer: an error code, or the content."""
    waits, answers = [], iter(answers)

    def urlopen(url, timeout):
        answer = next(answers)
        if isinstance(answer, int):
            raise urllib.error.HTTPError(url, answer, "error", {}, None)
        return io.BytesIO(answer)

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(download.time, "sleep", waits.append)
    return waits


def test_a_busy_server_is_tried_again(monkeypatch):
    waits = replies(monkeypatch, 503, 429, b"data")
    assert download.read_url("http://x/file") == b"data"
    assert waits == [2, 5]


def test_a_missing_file_fails_at_once(monkeypatch):
    waits = replies(monkeypatch, 404, b"data")
    with pytest.raises(urllib.error.HTTPError, match="404"):
        download.read_url("http://x/file")
    assert waits == []


def test_it_gives_up_when_the_server_stays_busy(monkeypatch):
    waits = replies(monkeypatch, *[503] * 5)
    with pytest.raises(urllib.error.HTTPError, match="503"):
        download.read_url("http://x/file")
    assert waits == [2, 5, 15, 30]


def test_changed_files_are_refused(monkeypatch):
    replies(monkeypatch, b"not the expected content")
    with pytest.raises(RuntimeError, match="checksum"):
        download.fetch("http://x/file", "0" * 64)
