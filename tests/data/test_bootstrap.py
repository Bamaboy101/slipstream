from __future__ import annotations

from pathlib import Path

from slipstream.data import bootstrap


def test_missing_archive_round_uses_direct_public_fallback(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    archive = tmp_path / "data" / "dumps" / "jolpica-f1-csv.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"test archive")
    calls: list[tuple[str, int, int, int | None]] = []

    class Dump:
        def __init__(self, cache_dir: Path, output_dir: Path, archive_path: Path) -> None:
            self.output_dir = output_dir

    class Direct:
        def __init__(self, cache_dir: Path, output_dir: Path) -> None:
            self.output_dir = output_dir

    def fake_download_rounds(pipeline, start_year, end_year, only_round=None):
        calls.append((type(pipeline).__name__, start_year, end_year, only_round))
        if isinstance(pipeline, Direct):
            target = pipeline.output_dir / "2026" / "23"
            target.mkdir(parents=True)
            (target / "event.json").write_text("{}", encoding="utf-8")
        return {}

    monkeypatch.setattr(bootstrap, "DumpFastF1Pipeline", Dump)
    monkeypatch.setattr(bootstrap, "FastF1Pipeline", Direct)
    monkeypatch.setattr(bootstrap, "download_rounds", fake_download_rounds)

    bootstrap.ensure_f1_data(tmp_path / "data" / "f1", 2026, 23)

    assert calls == [("Dump", 2018, 2026, None), ("Direct", 2026, 2026, 23)]
