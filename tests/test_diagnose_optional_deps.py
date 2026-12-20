import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

import mnemosyne
from mnemosyne import cli, diagnose
from mnemosyne.core.beam import BeamMemory
from mnemosyne.core.memory import init_db


def _entry(summary, check):
    return next(item for item in summary["entries"] if item["check"] == check)


def test_diagnose_version_falls_back_to_distribution_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delattr(mnemosyne, "__version__", raising=False)
    monkeypatch.setattr(diagnose.importlib.metadata, "version", lambda name: "9.9.9" if name == "mnemosyne-memory" else "0")

    summary = diagnose.run_diagnostics()

    version = _entry(summary, "mnemosyne_version")
    assert version["status"] == "OK"
    assert version["detail"] == "9.9.9"


def test_diagnose_treats_ctransformers_as_optional(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))

    summary = diagnose.run_diagnostics()
    ctransformers = _entry(summary, "ctransformers")

    assert ctransformers["status"] in {"OK", "OPTIONAL"}
    if ctransformers["status"] == "OPTIONAL":
        assert "local-GGUF fallback" in ctransformers["detail"]
    assert ctransformers["status"] not in {"MISSING", "ERROR"}


def test_run_diagnostics_counts_lowercase_error_status(tmp_path, monkeypatch):
    """Summary failures include lowercase statuses emitted by diagnostics."""
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(
        diagnose,
        "collect_runtime_diagnostics",
        lambda **kwargs: {
            "checks": [
                {"category": "test", "check": "lowercase_error", "status": "error", "detail": ""},
            ]
        },
    )

    summary = diagnose.run_diagnostics()

    assert _entry(summary, "lowercase_error")["status"] == "error"
    assert summary["checks_failed"] == sum(
        str(entry["status"]).upper() in {"MISSING", "NO", "ERROR"}
        for entry in summary["entries"]
    )


def test_diagnose_vector_guidance_uses_valid_sleep_actions(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(
        diagnose,
        "collect_runtime_diagnostics",
        lambda **kwargs: {
            "checks": [
                {"category": "deps", "check": "embeddings_available", "status": "YES", "detail": ""},
                {"category": "deps", "check": "sqlite_vec_available", "status": "YES", "detail": ""},
            ]
        },
    )

    summary = diagnose.run_diagnostics()

    finding = next(
        finding for finding in summary["key_findings"] if "episodic vectors=0" in finding
    )
    assert "mnemosyne_sleep" in finding
    assert "BeamMemory.sleep()" in finding
    assert "hermes" + " mnemosyne sleep" not in finding


def test_memory_orphan_diagnostics_tolerates_missing_optional_tables(tmp_path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT)")
    conn.execute("INSERT INTO memories (id, content) VALUES (?, ?)", ("legacy-live", "legacy row"))
    conn.commit()

    result = diagnose._memory_orphan_diagnostics(conn)

    assert result["foreign_keys_enabled"] == 0
    assert result["gists_total"] == 0
    assert result["gists_with_memory_id"] == 0
    assert result["gists_orphan_memory_id"] == 0
    assert result["memory_embeddings_total"] == 0
    assert result["memory_embeddings_orphan_memory_id"] == 0
    assert result["orphan_memory_id_overlap"] == 0


def test_diagnose_reports_memory_orphans_without_mutating_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnose, "LOG_DIR", tmp_path / "logs")
    data_dir = tmp_path / "data"
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(data_dir))
    db_path = data_dir / "mnemosyne.db"
    init_db(db_path)
    beam = BeamMemory(session_id="diagnose-orphans", db_path=db_path)
    conn = beam.conn
    # Build an intentionally inconsistent legacy fixture so diagnostics can
    # verify orphan reporting without mutating rows. Modern connections may
    # enable foreign-key enforcement, so disable it for this fixture setup.
    conn.execute("PRAGMA foreign_keys = OFF")

    conn.execute(
        "INSERT INTO working_memory (id, content, source) VALUES (?, ?, ?)",
        ("wm-live", "working row", "test"),
    )
    conn.execute(
        "INSERT INTO memories (id, content, source) VALUES (?, ?, ?)",
        ("legacy-live", "legacy row", "test"),
    )
    conn.execute(
        "INSERT INTO episodic_memory (id, content, source) VALUES (?, ?, ?)",
        ("em-live", "episodic row", "test"),
    )
    conn.execute(
        "INSERT INTO gists (id, text, memory_id) VALUES (?, ?, ?)",
        ("gist-live", "valid gist", "wm-live"),
    )
    conn.execute(
        "INSERT INTO gists (id, text, memory_id) VALUES (?, ?, ?)",
        ("gist-null", "gist with no source", None),
    )
    conn.execute(
        "INSERT INTO gists (id, text, memory_id) VALUES (?, ?, ?)",
        ("gist-orphan", "orphan gist", "missing-memory"),
    )
    conn.execute(
        "INSERT INTO memory_embeddings (memory_id, embedding_json, model) VALUES (?, ?, ?)",
        ("legacy-live", "[1.0]", "test"),
    )
    conn.commit()
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute(
        "INSERT INTO memory_embeddings (memory_id, embedding_json, model) VALUES (?, ?, ?)",
        ("missing-memory", "[0.0]", "test"),
    )
    conn.commit()

    before_counts = {
        table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("working_memory", "memories", "episodic_memory", "gists", "memory_embeddings")
    }

    summary = diagnose.run_diagnostics()

    after_counts = {
        table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("working_memory", "memories", "episodic_memory", "gists", "memory_embeddings")
    }
    assert after_counts == before_counts
    assert _entry(summary, "foreign_keys_enabled")["status"] == "NO"
    assert _entry(summary, "sqlite_quick_check")["status"] == "OK"
    assert _entry(summary, "gists_total")["status"] == "3"
    assert _entry(summary, "gists_orphan_memory_id")["status"] == "1"
    assert _entry(summary, "memory_embeddings_total")["status"] == "2"
    assert _entry(summary, "memory_embeddings_orphan_memory_id")["status"] == "1"
    assert _entry(summary, "orphan_memory_id_overlap")["status"] == "1"
    assert _entry(summary, "hygiene_noise_scanned")["status"] == "3"
    assert _entry(summary, "hygiene_noise_candidates")["status"] == "0"


@pytest.mark.parametrize(
    "repair_statuses", [["error"], ["skipped"], [None], ["repaired", "error"], []]
)
def test_cli_diagnose_unsuccessful_repair_is_a_process_failure(monkeypatch, repair_statuses):
    entries = []
    for repair_status in repair_statuses:
        entry = {"check": "vec_working_repair_status"}
        if repair_status is not None:
            entry["status"] = repair_status
        entries.append(entry)
    run_diagnostics_calls = []

    def run_diagnostics(**kwargs):
        run_diagnostics_calls.append(kwargs)
        return {
            "checks_passed": 1,
            "checks_total": 2,
            "key_findings": ["vec_working repair did not complete"],
            "entries": entries,
        }

    monkeypatch.setattr(diagnose, "run_diagnostics", run_diagnostics)

    with pytest.raises(SystemExit) as raised:
        cli.cmd_diagnose(["--repair-vec-working"])

    assert raised.value.code == 1
    assert run_diagnostics_calls == [{"repair_vec_working": True, "dry_run": False}]


def test_cli_diagnose_repaired_vec_working_succeeds(monkeypatch):
    run_diagnostics_calls = []

    def run_diagnostics(**kwargs):
        run_diagnostics_calls.append(kwargs)
        return {
            "checks_passed": 2,
            "checks_total": 2,
            "key_findings": [],
            "entries": [{"check": "vec_working_repair_status", "status": "repaired"}],
        }

    monkeypatch.setattr(diagnose, "run_diagnostics", run_diagnostics)

    cli.cmd_diagnose(["--repair-vec-working"])

    assert run_diagnostics_calls == [{"repair_vec_working": True, "dry_run": False}]


def test_cli_diagnose_skipped_repair_dry_run_does_not_exit(monkeypatch):
    run_diagnostics_calls = []

    def run_diagnostics(**kwargs):
        run_diagnostics_calls.append(kwargs)
        return {
            "checks_passed": 1,
            "checks_total": 2,
            "key_findings": ["vec_working repair skipped"],
            "entries": [{"check": "vec_working_repair_status", "status": "skipped"}],
        }

    monkeypatch.setattr(diagnose, "run_diagnostics", run_diagnostics)

    cli.cmd_diagnose(["--repair-vec-working", "--dry-run"])

    assert run_diagnostics_calls == [{"repair_vec_working": True, "dry_run": True}]


def _run_cold_process(data_dir, script, *args):
    env = {
        **os.environ,
        "MNEMOSYNE_DATA_DIR": str(data_dir),
        "MNEMOSYNE_NO_EMBEDDINGS": "1",
        "HERMES_HOME": str(data_dir / "hermes"),
    }
    result = subprocess.run(
        [sys.executable, "-c", script, *map(str, args)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("existing_default", [False, True])
def test_vec_working_dry_run_does_not_initialize_another_bank(tmp_path, existing_default):
    default_dir = tmp_path / "default"
    default_dir.mkdir()
    default_db = default_dir / "mnemosyne.db"
    if existing_default:
        with closing(sqlite3.connect(default_db)) as conn:
            conn.execute("CREATE TABLE sentinel (value TEXT)")
            conn.execute("INSERT INTO sentinel VALUES ('unchanged')")
            conn.commit()
    before = default_db.read_bytes() if existing_default else None

    target = tmp_path / "target.db"
    init_db(target)
    _run_cold_process(
        default_dir,
        """
from pathlib import Path
import sys
from mnemosyne import diagnose

diagnose.LOG_DIR = Path(sys.argv[2])
summary = diagnose.run_diagnostics(
    repair_vec_working=True, dry_run=True, db_path=Path(sys.argv[1])
)
checks = {entry["check"]: entry["status"] for entry in summary["entries"]}
assert Path(checks["db_path"]) == Path(sys.argv[1]).resolve(), checks
assert checks["vec_working_repair_status"] == "dry_run", checks
""",
        target,
        tmp_path / "logs",
    )

    if existing_default:
        assert default_db.read_bytes() == before
    else:
        assert not default_db.exists()


def test_cold_memory_import_leaves_database_initialization_to_first_write(tmp_path):
    _run_cold_process(
        tmp_path,
        """
import os
from pathlib import Path
from mnemosyne.core import memory

db_path = Path(os.environ["MNEMOSYNE_DATA_DIR"]) / "mnemosyne.db"
assert not db_path.exists()
memory_id = memory.remember("A synthetic first-write marker.")
assert db_path.is_file()
assert memory.get(memory_id)["content"] == "A synthetic first-write marker."
""",
    )
