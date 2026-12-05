from songe import local_tuning
from songe.platform.linux import pressure

GB = 2**30


def test_psi_floors_keep_streaming_stalls_out_of_critical(monkeypatch):
    monkeypatch.setattr(local_tuning, "PSI_CRITICAL_FLOOR", 60.0)
    monkeypatch.setattr(local_tuning, "PSI_WARN_FLOOR", 10.0)
    # 31% stall while int8 experts stream from disk, 8 of 32 GB free, median 2%.
    assert pressure(8 * GB, 32 * GB, 31.0, 2.0) == "warn"
    assert pressure(8 * GB, 32 * GB, 3.0, 1.0) == "normal"
    assert pressure(8 * GB, 32 * GB, 70.0, 2.0) == "critical"


def test_defaults_are_upstream(monkeypatch):
    assert local_tuning.number("SONGE_UNSET_FOR_TEST", 0.1) == 0.1
    monkeypatch.setenv("SONGE_X", "nope")
    assert local_tuning.number("SONGE_X", 2.0) == 2.0


def test_heavy_lease_needs_a_live_pid(monkeypatch, tmp_path):
    import os

    lease = tmp_path / "lease"
    monkeypatch.setattr(local_tuning, "HEAVY_LEASE", "")
    assert local_tuning.heavy_allowed()
    monkeypatch.setattr(local_tuning, "HEAVY_LEASE", str(lease))
    assert not local_tuning.heavy_allowed()
    lease.write_text(f"{os.getpid()}\n")
    assert local_tuning.heavy_allowed()
    lease.write_text("999999999\n")
    assert not local_tuning.heavy_allowed()


def test_local_llama_tools(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from songe.artifacts import tools

    for f in ("src/convert_hf_to_gguf.py", "src/convert_lora_to_gguf.py", "llama-quantize"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("")
    monkeypatch.setenv("SONGE_LLAMA_TOOLS", str(tmp_path))
    chain = tools.fetch(SimpleNamespace(name="linux", data_dir=lambda: "/nonexistent"))
    assert chain.convert_lora == tmp_path / "src/convert_lora_to_gguf.py"
    assert chain.source == tmp_path / "src"


def test_reading_cache_put_skips_locked_store():
    import sqlite3
    from contextlib import contextmanager

    from songe.reading.client import cache_put

    class Locked:
        @contextmanager
        def connect(self):
            raise sqlite3.OperationalError("database is locked")
            yield

    cache_put(Locked(), "k", "n", {"a": 1})  # no exception


def test_reading_save_waits_out_a_locked_store(monkeypatch):
    import sqlite3

    from songe.reading import store as rs

    calls = []

    def save(*args):
        calls.append(args)
        if len(calls) < 3:
            raise sqlite3.OperationalError("database is locked")
        return "ok"

    monkeypatch.setattr(rs, "save", save)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert rs._saved_when_unlocked(1, 2) == "ok" and len(calls) == 3
