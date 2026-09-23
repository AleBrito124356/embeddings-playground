"""End-to-end CLI behaviour: offline runs, friendly errors, exit codes."""

from __future__ import annotations

import os

import pytest

from embeddings_playground import cli

openai = pytest.importorskip("openai")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Every CLI test runs in a temp cwd with its own cache and no real keys."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBEDDINGS_PLAYGROUND_CACHE_DIR", str(tmp_path / ".cache"))
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDINGS_PROVIDER", raising=False)
    # main() loads .env from the cwd; make sure no stray file can leak in.
    monkeypatch.setattr(cli, "_load_dotenv", lambda: None)


def _sdk_error(cls, message, status=None):
    """Instantiate an openai exception without its version-specific __init__."""
    exc = cls.__new__(cls)
    Exception.__init__(exc, message)
    if status is not None:
        exc.status_code = status
    return exc


class _FailingOpenAI:
    """Stands in for openai.OpenAI; every embeddings call raises ``error``."""

    error: BaseException = None  # set per test
    created = 0

    def __init__(self, *args, **kwargs):
        type(self).created += 1
        outer = self

        class _Embeddings:
            def create(self, **kwargs):
                raise type(outer).error

        self.embeddings = _Embeddings()


@pytest.mark.parametrize(
    "error, expected",
    [
        (lambda: _sdk_error(openai.APIConnectionError, "Connection error."), "Could not reach NVIDIA NIM"),
        (lambda: _sdk_error(openai.AuthenticationError, "Error code: 401", 401), "rejected the API key"),
        (lambda: _sdk_error(openai.RateLimitError, "Error code: 429", 429), "rate limit"),
    ],
)
def test_nim_api_failures_exit_1_without_traceback(monkeypatch, capsys, error, expected):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-dummy-offline")
    _FailingOpenAI.error = error()
    monkeypatch.setattr(openai, "OpenAI", _FailingOpenAI)
    code = cli.main(["search", "hello", "--provider", "nim", "--no-cache"])
    err = capsys.readouterr().err
    assert code == 1
    assert expected in err
    assert "Traceback" not in err
    assert "--provider hash" in err  # always points at the offline way out


def test_missing_nim_key_is_friendly(capsys):
    assert cli.main(["search", "hello", "--provider", "nim"]) == 1
    err = capsys.readouterr().err
    assert "NVIDIA_API_KEY is not set" in err and "demo" in err


def test_compare_with_zero_available_providers_exits_nonzero(capsys):
    code = cli.main(["compare", "--providers", "nim"])
    captured = capsys.readouterr()
    assert code == 1
    assert "No providers were available" in captured.out


def test_bad_k_list_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["compare", "--providers", "hash", "--k", "1,top3"])
    assert info.value.code == 2
    assert "'top3' is not a whole number" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["1.5", "0", "-0.2", "abc"])
def test_threshold_outside_unit_interval_is_rejected(capsys, value):
    with pytest.raises(SystemExit) as info:
        cli.main(["dedup", "--provider", "hash", "--threshold", value])
    assert info.value.code == 2
    assert "--threshold" in capsys.readouterr().err


def test_unknown_provider_is_rejected_at_parse_time(capsys):
    with pytest.raises(SystemExit):
        cli.main(["search", "x", "--provider", "bogus"])
    assert "Unknown provider 'bogus'" in capsys.readouterr().err


def test_env_var_sets_default_provider(monkeypatch, capsys):
    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "offline")
    assert cli.main(["search", "black hole light", "-k", "2"]) == 0
    assert "provider: hash" in capsys.readouterr().out


def test_cluster_k_larger_than_corpus_exits_1(capsys):
    assert cli.main(["cluster", "--provider", "hash", "-k", "50"]) == 1
    err = capsys.readouterr().err
    assert "-k 50 is out of range: 40 documents allow 2 to 39 clusters" in err
    assert "Traceback" not in err


def test_dedup_missing_column_exits_1(capsys):
    assert cli.main(["dedup", "--provider", "hash", "--column", "body", "--output", "o.csv"]) == 1
    err = capsys.readouterr().err
    assert "column 'body' not found" in err and "['id', 'text']" in err


def test_no_nim_and_labeler_nim_conflict(capsys):
    assert cli.main(["cluster", "--provider", "hash", "--no-nim", "--labeler", "nim"]) == 1
    assert "contradicts" in capsys.readouterr().err
