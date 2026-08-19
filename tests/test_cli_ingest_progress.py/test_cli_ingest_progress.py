"""Tests for --quiet flag and progress output on the 'ingest' CLI subcommand."""

import io
import sys
import types
from pathlib import Path

import pytest


# --- helpers (mirror patterns from existing tests/test_cli.py) ---


def _run_main_argv(argv):
    """Run the CLI's main() with the given argv, capturing stdout/stderr.

    Builds a tiny in-memory 'ingest' fake so no embeddings/vector store
    or filesystem is touched — the only production code exercised here
    lives in the argparse + dispatch + print branches inside cli.py.
    """
    import rag_python.cli as cli_mod

    captured_out = io.StringIO()
    captured_err = io.StringIO()

    # Build a stub RAG class whose ingest() returns a fixed chunk count
    # and accepts any args. We patch _build_rag so the CLI never reaches
    # real vector-store code.
    class _FakeRAG:
        def __init__(self, cfg):
            pass

        def ingest(self, paths, reindex=False):
            # paths is a list of strings in the real implementation.
            # Return a deterministic fake count proportional to the input
            # so callers can assert on the summary line if they want.
            n = 0
            for p in paths or []:


def test_quiet_mode_produces_no_stdout(tmp_path):
    """With --quiet, the ingest dispatch must print NOTHING to stdout."""
    p1 = tmp_path / "a.md"
    p2 = tmp_path / "b.txt"
    p1.write_text("# hello")
    p2.write_text("hi")

    out, _err = _run_main_argv(["ingest", "--quiet", str(p1), str(p2)])

    assert out.strip() == ""


def test_default_mode_prints_progress_and_summary(tmp_path):
    """Non-quiet: stdout must contain both the progress hint and the count."""
    p1 = tmp_path / "alpha.md"
    p2 = tmp_path / "beta.txt"
    p3 = tmp_path / "notes.md"
    for p in (p1, p2, p3):
        p.write_text("x")

    out, _err = _run_main_argv(["ingest", str(p1), str(p2), str(p3)])

    assert "Ingesting 3" in out or "Ingesting 3 paths" in out
    assert "alpha.md" in out or "beta.txt" in out or "notes.md" in out
    assert "13" in out or "chunks" in out.lower() or "Ingested" in out


def test_single_path_says_path_not_paths(tmp_path):
    """UX polish: singular "1 path" for exactly one input."""
    p = tmp_path / "only.md"
    p.write_text("yep")


    out, _ = _run_main_argv(["ingest", str(p)])

    assert "1 path" in out
    assert "1 paths" not in out


def test_long_path_list_is_ellipsised(tmp_path):
    """With >3 paths the preview should truncate with '...'."""
    files = [tmp_path / f"f{i}.txt" for i in range(6)]
    for f in files:
        f.write_text("1")

    out, _ = _run_main_argv(["ingest", *(str(f) for f in files)])

    assert "6 paths" in out
    assert "..." in out


def test_short_flag_q_is_silent(tmp_path):
    """Short alias -q behaves exactly like --quiet."""
    files = [tmp_path / "one.txt", tmp_path / "two.md"]
    for f in files:
        f.write_text("z")

    out, _ = _run_main_argv(["ingest", "-q", *(str(f) for f in files)])
    assert out.strip() == ""
            return n

        def query(self, *a, **kw):
            return "stub answer"

    original_build_rag = cli_mod._build_rag
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    try:
        sys.stdout = captured_out
        sys.stderr = captured_err
        cli_mod._build_rag = lambda _args: _FakeRAG(_args)
        cli_mod.main(argv)
    finally:
        cli_mod._build_rag = original_build_rag
        sys.stdout = original_stdout
        sys.stderr = original_stderr

    return captured_out.getvalue(), captured_err.getvalue()


# --- tests ---


def test_quiet_flag_is_registered():
    """The ingest subparser must accept both -q and --quiet."""
    from rag_python.cli import _make_parser

    parser = _make_parser()
    try:
        ns = parser.parse_args(["ingest", "--quiet", "foo.md"])
    except SystemExit as exc:
        pytest.fail(f"--quiet flag not registered; parse_args exited: {exc}")
    assert ns.quiet is True

    ns2 = parser.parse_args(["ingest", "-q", "foo.md"])
    assert ns2.quiet is True

    ns3 = parser.parse_args(["ingest", "foo.md"])
    assert ns3.quiet is False
