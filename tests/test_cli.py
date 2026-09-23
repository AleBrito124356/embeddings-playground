"""End-to-end CLI behaviour: offline runs, friendly errors, exit codes."""

from __future__ import annotations

import json
import os

import pytest

from embeddings_playground import cli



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
    "error_name, status, expected",
    [
        ("APIConnectionError", None, "Could not reach NVIDIA NIM"),
        ("AuthenticationError", 401, "rejected the API key"),
        ("RateLimitError", 429, "rate limit"),
    ],
)
def test_nim_api_failures_exit_1_without_traceback(monkeypatch, capsys, error_name, status, expected):
    openai = pytest.importorskip("openai")  # only these tests need the [nim] extra
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-dummy-offline")
    _FailingOpenAI.error = _sdk_error(getattr(openai, error_name), "simulated", status)
    monkeypatch.setattr(openai, "OpenAI", _FailingOpenAI)
    code = cli.main(["search", "hello", "--provider", "nim", "--no-cache"])
    err = capsys.readouterr().err
    assert code == 1
    assert expected in err
    assert "Traceback" not in err
    assert "--provider hash" in err  # always points at the offline way out
    assert _FailingOpenAI.created >= 1  # the fake client really was used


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


# --- end-to-end smoke of every subcommand, offline, into tmp_path -------------

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def test_search_smoke(capsys):
    assert cli.main(["search", "how do I stop my code from breaking", "--provider", "hash", "-k", "3"]) == 0
    out = capsys.readouterr().out
    assert "Semantic search" in out and "Lexical baseline" in out


def test_search_on_your_own_csv(capsys):
    code = cli.main([
        "search", "reset my password", "--provider", "hash", "-k", "2",
        "--corpus", os.path.join(FIXTURES, "support_tickets.csv"),
        "--text-column", "body", "--id-column", "ticket_id",
    ])
    assert code == 0
    assert "T-10" in capsys.readouterr().out


def test_viz_smoke(tmp_path):
    assert cli.main(["viz", "--provider", "hash", "--method", "pca", "--out", "maps/corpus"]) == 0
    assert (tmp_path / "maps" / "corpus.png").stat().st_size > 5_000
    assert "const POINTS" in (tmp_path / "maps" / "corpus.html").read_text(encoding="utf-8")


def test_cluster_smoke_on_bundled_and_unlabeled_data(tmp_path, capsys):
    assert cli.main(["cluster", "--provider", "hash", "-k", "5", "--labeler", "keywords"]) == 0
    out = capsys.readouterr().out
    assert "purity" in out and "adjusted Rand" in out
    code = cli.main([
        "cluster", "--provider", "hash", "--corpus", os.path.join(FIXTURES, "support_tickets.csv"),
        "--text-column", "body", "--output", "tickets_clusters.csv",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "keywords (c-TF-IDF)" in out and "purity" not in out
    assert (tmp_path / "tickets_clusters.csv").exists()


def test_compare_smoke_with_report(tmp_path, capsys):
    code = cli.main(["compare", "--providers", "hash,bm25", "--bootstrap", "300", "--report", "out/bakeoff"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Is it really better?" in out
    data = json.loads((tmp_path / "out" / "bakeoff.json").read_text(encoding="utf-8"))
    assert data["config"]["n_queries"] == 40
    assert (tmp_path / "out" / "bakeoff.md").exists()


def test_compare_byo_corpus_needs_matching_eval(tmp_path, capsys):
    corpus = tmp_path / "docs.csv"
    corpus.write_text("id,text\na,rockets and orbits\nb,bread and flour\nc,bonds and coupons\n", encoding="utf-8")
    assert cli.main(["compare", "--providers", "bm25", "--corpus", str(corpus)]) == 1
    assert "needs a matching --eval" in capsys.readouterr().err
    evalset = tmp_path / "eval.csv"
    evalset.write_text("text,relevant\norbiting rockets,a\nflour,b;c\n", encoding="utf-8")
    assert cli.main(["compare", "--providers", "hash,bm25", "--corpus", str(corpus), "--eval", str(evalset), "--k", "1,2"]) == 0
    bad = tmp_path / "bad.csv"
    bad.write_text("text,relevant\nx,zzz\n", encoding="utf-8")
    assert cli.main(["compare", "--providers", "bm25", "--corpus", str(corpus), "--eval", str(bad)]) == 1
    assert "not in the corpus" in capsys.readouterr().err


def test_dedup_smoke(tmp_path, capsys):
    code = cli.main(["dedup", "--provider", "hash", "--threshold", "0.25", "--output", "d.csv", "--block-size", "5"])
    assert code == 0
    import csv

    rows = list(csv.DictReader(open(tmp_path / "d.csv", encoding="utf-8")))
    assert len(rows) == 16
    assert sum(r["is_near_duplicate"] == "True" for r in rows) == 8
    assert "4 group(s)" in capsys.readouterr().out


def test_demo_smoke(tmp_path, capsys):
    assert cli.main(["demo", "--out", "demo"]) == 0
    written = sorted(p.name for p in (tmp_path / "demo").iterdir())
    assert written == [
        "bakeoff.json", "bakeoff.md", "clusters.csv", "corpus_map.html", "corpus_map.png",
        "dedup_annotated.csv",
    ]
    out = capsys.readouterr().out
    assert "1/5" in out and "5/5" in out


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    for command in ("search", "viz", "cluster", "compare", "dedup", "demo"):
        assert command in out
