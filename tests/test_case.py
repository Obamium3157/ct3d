import json
from concurrent.futures import CancelledError, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Barrier, Event

import pytest

from ct3d.core.case import CaseDirectory
from ct3d.core.manifest import MANIFEST_SCHEMA_VERSION, CaseManifest, ManifestError


def _write_volume(directory: Path) -> None:
    (directory / "volume.nii.gz").write_bytes(b"synthetic volume")


def test_case_is_initialized_and_reopened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    case = CaseDirectory()
    assert case.path.parent == tmp_path / "cases"
    assert case.path.name.startswith("case_")
    assert {path.name for path in case.path.iterdir() if path.is_dir()} == {
        "00_input",
        "00_preparation",
        "01_segmentation",
        "02_edits",
        "03_effective",
        "04_meshes",
        "05_planning",
        "reports",
        "logs",
    }
    manifest = json.loads((case.path / "manifest.json").read_bytes())
    assert manifest == {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "case_id": case.path.name,
        "stages": {},
    }
    assert CaseDirectory(case.path.name).read_manifest() == case.read_manifest()


def test_cached_runs_track_input_hashes_parameters_profile_and_version(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"first")
    root = tmp_path / "cases"
    case = CaseDirectory("sample", root=root)
    inputs = {"scan": source}
    settings = {"crop": [1, 2], "fast": False}
    stage = "00_input"
    first = case.run_stage(
        stage, _write_volume, version="1", inputs=inputs, parameters=settings
    )
    run = case.read_manifest().stages[stage].runs[0]
    assert run.run_id == first.name
    assert run.outputs == ["volume.nii.gz"]
    assert run.input_hashes == {"scan": sha256(b"first").hexdigest()}
    assert run.parameters == settings
    assert run.version == "1"

    def unexpected_writer(directory: Path) -> None:
        pytest.fail("the writer ran despite a cache hit")

    reopened = CaseDirectory("sample", root=root)
    for version, parameters, profile in [
        ("2", settings, None),
        ("1", {"crop": [2, 1], "fast": False}, None),
        ("1", settings, "debug"),
    ]:
        other = reopened.run_stage(
            stage,
            _write_volume,
            version=version,
            inputs=inputs,
            parameters=parameters,
            profile=profile,
        )
        assert other != first
    assert (
        reopened.run_stage(
            stage,
            unexpected_writer,
            version="1",
            inputs=inputs,
            parameters={"fast": False, "crop": [1, 2]},
        )
        == first
    )
    assert reopened.read_manifest().stages[stage].current == first.name

    source.write_bytes(b"next!")
    newest = reopened.run_stage(
        stage, _write_volume, version="1", inputs=inputs, parameters=settings
    )
    assert newest != first
    assert (first / "volume.nii.gz").read_bytes() == b"synthetic volume"


def test_forced_runs_and_missing_outputs(tmp_path: Path) -> None:
    case = CaseDirectory(root=tmp_path)
    first = case.run_stage(
        "00_input", _write_volume, version="1", inputs={}, parameters={}
    )
    second = case.run_stage(
        "00_input", _write_volume, version="1", inputs={}, parameters={}, force=True
    )
    assert first != second
    assert (first / "volume.nii.gz").is_file()
    (second / "volume.nii.gz").unlink()
    assert (
        case.run_stage("00_input", _write_volume, version="1", inputs={}, parameters={})
        == first
    )
    (first / "volume.nii.gz").unlink()
    rebuilt = case.run_stage(
        "00_input", _write_volume, version="1", inputs={}, parameters={}
    )
    assert rebuilt not in (first, second)


def test_failed_stage_leaves_previous_manifest_and_artifacts_intact(
    tmp_path: Path,
) -> None:
    case = CaseDirectory(root=tmp_path)
    original = case.run_stage(
        "00_input", _write_volume, version="1", inputs={}, parameters={}
    )
    before = (case.path / "manifest.json").read_bytes()

    def fail(directory: Path) -> None:
        (directory / "volume.nii.gz").write_bytes(b"partial")
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        case.run_stage("00_input", fail, version="2", inputs={}, parameters={})
    assert (case.path / "manifest.json").read_bytes() == before
    assert list(original.parent.iterdir()) == [original]
    assert (original / "volume.nii.gz").read_bytes() == b"synthetic volume"


def test_failed_manifest_replace_preserves_current_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = CaseDirectory(root=tmp_path)
    original = case.run_stage(
        "00_input", _write_volume, version="1", inputs={}, parameters={}
    )
    before = case.read_manifest()

    def fail(source: Path, destination: Path) -> Path:
        raise PermissionError("cannot replace manifest")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail)
        with pytest.raises(PermissionError, match="cannot replace manifest"):
            case.run_stage(
                "00_input", _write_volume, version="2", inputs={}, parameters={}
            )
    assert case.read_manifest() == before
    assert (original / "volume.nii.gz").read_bytes() == b"synthetic volume"
    assert not list(case.path.glob("*.tmp"))
    retried = case.run_stage(
        "00_input", _write_volume, version="2", inputs={}, parameters={}
    )
    assert case.read_manifest().stages["00_input"].current == retried.name


@pytest.mark.parametrize("force", [False, True])
def test_cancel_before_publication_preserves_current_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force: bool
) -> None:
    case = CaseDirectory(root=tmp_path)
    original = case.run_stage(
        "00_input", _write_volume, version="1", inputs={}, parameters={}
    )
    current = case.run_stage(
        "00_input", _write_volume, version="2", inputs={}, parameters={}
    )
    manifest_path = case.path / "manifest.json"
    before = manifest_path.read_bytes()
    cancelled = Event()
    load = case._load_manifest

    def signal_during_publication():
        cancelled.set()
        return load()

    def writer(workspace: Path) -> None:
        assert force, "a cache hit must not call the writer"
        _write_volume(workspace)

    monkeypatch.setattr(case, "_load_manifest", signal_during_publication)
    with pytest.raises(CancelledError):
        case.run_stage(
            "00_input",
            writer,
            version="1",
            inputs={},
            parameters={},
            force=force,
            cancelled=cancelled,
        )

    assert manifest_path.read_bytes() == before
    assert set(original.parent.iterdir()) == {original, current}


@pytest.mark.parametrize("versions", [("1", "2"), ("1", "1")])
def test_overlapping_publications(tmp_path: Path, versions: tuple[str, str]) -> None:
    case = CaseDirectory(root=tmp_path)
    ready = Barrier(2, timeout=10)

    def writer(directory: Path) -> None:
        _write_volume(directory)
        ready.wait()

    def publish(version: str) -> Path:
        return case.run_stage(
            "00_input", writer, version=version, inputs={}, parameters={}
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        directories = list(pool.map(publish, versions))
    history = case.read_manifest().stages["00_input"]
    assert len(history.runs) == len(set(versions))
    assert {run.run_id for run in history.runs} == {path.name for path in directories}
    assert history.current == history.runs[-1].run_id


def test_unsupported_manifest_is_preserved(tmp_path: Path) -> None:
    case = CaseDirectory("sample", root=tmp_path)
    manifest_path = case.path / "manifest.json"
    contents = json.dumps(
        {
            "schema_version": MANIFEST_SCHEMA_VERSION + 1,
            "case_id": "sample",
            "stages": {},
        }
    ).encode()
    manifest_path.write_bytes(contents)
    with pytest.raises(ManifestError):
        CaseDirectory("sample", root=tmp_path)
    assert manifest_path.read_bytes() == contents


def test_v1_case_keeps_input_history_and_cache_on_migration(tmp_path: Path) -> None:
    case = CaseDirectory("sample", root=tmp_path)
    original = case.run_stage(
        "00_input", _write_volume, version="1", inputs={}, parameters={}
    )
    manifest_path = case.path / "manifest.json"
    v1 = json.loads(manifest_path.read_bytes())
    v1["schema_version"] = 1
    manifest_path.write_text(json.dumps(v1), encoding="utf-8")
    (case.path / "00_preparation").rmdir()

    reopened = CaseDirectory("sample", root=tmp_path)
    assert reopened.read_manifest().schema_version == 2
    assert (
        reopened.run_stage(
            "00_input", _write_volume, version="1", inputs={}, parameters={}
        )
        == original
    )
    assert json.loads(manifest_path.read_bytes()) == v1
    prepared = reopened.run_stage(
        "00_preparation",
        _write_volume,
        version="1",
        inputs={"volume": original / "volume.nii.gz"},
        parameters={},
    )
    updated = json.loads(manifest_path.read_bytes())
    assert updated["schema_version"] == 2
    assert updated["stages"]["00_input"] == v1["stages"]["00_input"]
    assert updated["stages"]["00_preparation"]["current"] == prepared.name


def test_manifest_schema_matches_model() -> None:
    path = Path(__file__).resolve().parents[1] / "schemas" / "manifest.schema.json"
    assert json.loads(path.read_bytes()) == {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **CaseManifest.model_json_schema(),
    }


def test_failed_manifest_publication_leaves_no_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = CaseDirectory(root=tmp_path)

    def write(directory: Path) -> None:
        (directory / "report.txt").write_text("synthetic", encoding="utf-8")

    def fail(_manifest: CaseManifest) -> None:
        raise OSError("manifest write failed")

    with monkeypatch.context() as patch:
        patch.setattr(case, "_save_manifest", fail)
        with pytest.raises(OSError, match="manifest write failed"):
            case.run_stage("reports", write, version="1", inputs={}, parameters={})
    assert list((case.path / "reports").iterdir()) == []
    assert not case.read_manifest().stages
    result = case.run_stage("reports", write, version="1", inputs={}, parameters={})
    assert list(result.parent.iterdir()) == [result]


def test_reopen_recovers_only_interrupted_publications(tmp_path: Path) -> None:
    case = CaseDirectory(root=tmp_path)

    def write(directory: Path) -> None:
        (directory / "report.txt").write_text("synthetic", encoding="utf-8")

    published = case.run_stage("reports", write, version="1", inputs={}, parameters={})
    abandoned = published.with_name("0" * 32)
    abandoned.mkdir()
    write(abandoned)
    untracked = published.with_name("1" * 32)
    untracked.mkdir()
    for run in (published, abandoned):
        run.with_name(f".publishing-{run.name}").touch()

    reopened = CaseDirectory(case.path.name, root=tmp_path)
    assert set(published.parent.iterdir()) == {published, untracked}
    assert (
        reopened.run_stage("reports", write, version="1", inputs={}, parameters={})
        == published
    )


def test_required_current_run_is_checked_at_publication(tmp_path: Path) -> None:
    case = CaseDirectory(root=tmp_path)

    def write(directory: Path) -> None:
        (directory / "synthetic.txt").write_text("synthetic", encoding="utf-8")

    original = case.run_stage("00_input", write, version="1", inputs={}, parameters={})

    def change_upstream(directory: Path) -> None:
        case.run_stage(
            "00_input", write, version="1", inputs={}, parameters={}, force=True
        )
        write(directory)

    with pytest.raises(ValueError, match="00_input changed"):
        case.run_stage(
            "00_preparation",
            change_upstream,
            version="1",
            inputs={},
            parameters={},
            required_current={"00_input": original.name},
        )
    assert list((case.path / "00_preparation").iterdir()) == []
    assert "00_preparation" not in case.read_manifest().stages
