import pytest

from barbet.apps import (
    Barbet,
    _detect_domain_from_markers,
    _marker_gene_warning,
    _resolve_auto_domain,
    _validate_domain_flags,
)

ARCHAEA_BASE = "https://figshare.unimelb.edu.au/ndownloader/files/56332157"
ARCHAEA_LARGE = "https://figshare.unimelb.edu.au/ndownloader/files/56332160"
BACTERIA_BASE = "https://figshare.unimelb.edu.au/ndownloader/files/56307671"
BACTERIA_LARGE = "https://figshare.unimelb.edu.au/ndownloader/files/56307647"


def make_markers(n_bacteria=0, n_archaea=0):
    return {
        "bac120": [f"PF{i:05d}.1.1.fa" for i in range(n_bacteria)],
        "ar53": [f"TIGR{i:05d}.1.fa" for i in range(n_archaea)],
    }


def test_domain_uses_marker_fraction_not_raw_count():
    # One archaeal marker is 1/53 of its set; one bacterial marker is only
    # 1/120 of its set. GTDB-Tk therefore selects the archaeal model.
    markers = make_markers(n_bacteria=1, n_archaea=1)
    assert _detect_domain_from_markers(markers) == "ar53"


def test_domain_selects_bacteria_when_bacterial_fraction_is_higher():
    markers = make_markers(n_bacteria=3, n_archaea=1)
    assert _detect_domain_from_markers(markers) == "bac120"


def test_domain_defaults_to_bacteria_without_markers():
    assert _detect_domain_from_markers(make_markers()) == "bac120"


def test_domain_tie_defaults_to_bacteria():
    markers = make_markers(n_bacteria=120, n_archaea=53)
    assert _detect_domain_from_markers(markers) == "bac120"


def test_auto_domain_for_single_domain_batch():
    assert _resolve_auto_domain({"a": make_markers(n_bacteria=10)}) == "bac120"
    assert _resolve_auto_domain({"a": make_markers(n_archaea=10)}) == "ar53"


def test_auto_domain_rejects_mixed_batch():
    with pytest.raises(ValueError, match="both archaeal and bacterial"):
        _resolve_auto_domain(
            {
                "bacterium": make_markers(n_bacteria=10),
                "archaeon": make_markers(n_archaea=10),
            }
        )


def test_domain_flags_are_mutually_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        _validate_domain_flags(archaea=True, bacteria=True)


def test_checkpoint_uses_detected_domain():
    app = Barbet.__new__(Barbet)
    app._prediction_domain = "ar53"
    assert (
        app.checkpoint(checkpoint=None, large=False, archaea=False, bacteria=False)
        == ARCHAEA_BASE
    )
    assert (
        app.checkpoint(checkpoint=None, large=True, archaea=False, bacteria=False)
        == ARCHAEA_LARGE
    )

    app._prediction_domain = "bac120"
    assert (
        app.checkpoint(checkpoint=None, large=False, archaea=False, bacteria=False)
        == BACTERIA_BASE
    )
    assert (
        app.checkpoint(checkpoint=None, large=True, archaea=False, bacteria=False)
        == BACTERIA_LARGE
    )


def test_checkpoint_flags_override_detected_domain():
    app = Barbet.__new__(Barbet)
    app._prediction_domain = "bac120"
    assert (
        app.checkpoint(checkpoint=None, large=False, archaea=True, bacteria=False)
        == ARCHAEA_BASE
    )

    app._prediction_domain = "ar53"
    assert (
        app.checkpoint(checkpoint=None, large=False, archaea=False, bacteria=True)
        == BACTERIA_BASE
    )


def test_checkpoint_rejects_conflicting_overrides():
    app = Barbet.__new__(Barbet)
    with pytest.raises(ValueError, match="mutually exclusive"):
        app.checkpoint(checkpoint=None, large=False, archaea=True, bacteria=True)


def test_explicit_checkpoint_bypasses_domain_selection():
    app = Barbet.__new__(Barbet)
    app._prediction_domain = "ar53"
    path = "/path/to/explicit.ckpt"
    assert (
        app.checkpoint(checkpoint=path, large=False, archaea=False, bacteria=False)
        == path
    )


@pytest.fixture(autouse=True)
def _no_ambient_models_dir(monkeypatch):
    # Keep URL assertions independent of a developer's downloaded models.
    monkeypatch.delenv("BARBET_MODELS_DIR", raising=False)


def test_checkpoint_prefers_models_dir(tmp_path, monkeypatch):
    checkpoint = tmp_path / "barbet-ar53-ESM12-large.ckpt"
    checkpoint.write_bytes(b"not a real checkpoint")
    monkeypatch.setenv("BARBET_MODELS_DIR", str(tmp_path))

    app = Barbet.__new__(Barbet)
    app._prediction_domain = "ar53"
    assert (
        app.checkpoint(checkpoint=None, large=True, archaea=False, bacteria=False)
        == str(checkpoint)
    )


def test_checkpoint_falls_back_to_url_when_models_dir_lacks_file(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("BARBET_MODELS_DIR", str(tmp_path))

    app = Barbet.__new__(Barbet)
    app._prediction_domain = "bac120"
    assert (
        app.checkpoint(checkpoint=None, large=False, archaea=False, bacteria=False)
        == BACTERIA_BASE
    )


def test_explicit_checkpoint_beats_models_dir(tmp_path, monkeypatch):
    (tmp_path / "barbet-bac120-ESM6-base.ckpt").write_bytes(b"placeholder")
    monkeypatch.setenv("BARBET_MODELS_DIR", str(tmp_path))

    app = Barbet.__new__(Barbet)
    app._prediction_domain = "bac120"
    assert (
        app.checkpoint(
            checkpoint="/explicit.ckpt", large=False, archaea=False, bacteria=False
        )
        == "/explicit.ckpt"
    )


def test_models_dir_provides_marker_databases(tmp_path, monkeypatch):
    hmm = tmp_path / "Pfam-A.hmm"
    hmm.write_text("HMMER3/f\n")
    monkeypatch.setenv("BARBET_MODELS_DIR", str(tmp_path))

    from barbet.apps import _models_dir_file

    assert _models_dir_file("Pfam-A.hmm") == hmm
    assert _models_dir_file("tigrfam.hmm") is None


def test_download_models_requires_destination(monkeypatch):
    app = Barbet()
    with pytest.raises(ValueError, match="BARBET_MODELS_DIR"):
        app.download_models(models_dir=None, force=False)


def test_download_models_fetches_standard_files(tmp_path, monkeypatch):
    from pathlib import Path

    import torchapp.download as download

    from barbet.apps import MARKER_DATABASES, STANDARD_CHECKPOINTS

    calls = []
    monkeypatch.setattr(
        download,
        "cached_download",
        lambda url, path, force=False: calls.append((Path(path).name, url)),
    )

    app = Barbet()
    app.download_models(models_dir=str(tmp_path), force=True)

    expected = dict(STANDARD_CHECKPOINTS, **MARKER_DATABASES)
    assert dict(calls) == expected
    assert all((tmp_path / name).parent == tmp_path for name, _ in calls)


def test_download_models_uses_env_dir(tmp_path, monkeypatch):
    from pathlib import Path

    import torchapp.download as download

    monkeypatch.setenv("BARBET_MODELS_DIR", str(tmp_path))
    targets = []
    monkeypatch.setattr(
        download,
        "cached_download",
        lambda url, path, force=False: targets.append(Path(path).parent),
    )

    app = Barbet()
    app.download_models(models_dir=None, force=False)

    assert targets and all(parent == tmp_path for parent in targets)


def test_download_models_prefetches_esm(tmp_path, monkeypatch):
    from pathlib import Path

    import torch
    import torchapp.download as download

    monkeypatch.setattr(download, "cached_download", lambda *a, **k: None)
    hub = tmp_path / "hub"
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(hub))
    monkeypatch.setattr(torch.hub, "set_dir", lambda path: None)
    calls = []
    monkeypatch.setattr(
        torch.hub,
        "download_url_to_file",
        lambda url, path: calls.append((url, Path(path).name)),
    )

    app = Barbet()
    app.download_models(models_dir=str(tmp_path), force=False, esm_layers="6, 12")

    assert [name for _, name in calls] == [
        "esm2_t6_8M_UR50D.pt",
        "esm2_t12_35M_UR50D.pt",
    ]
    assert all(
        url.startswith("https://dl.fbaipublicfiles.com/fair-esm/models/")
        for url, _ in calls
    )


def test_download_models_rejects_unknown_esm_layers(tmp_path, monkeypatch):
    import torch
    import torchapp.download as download

    monkeypatch.setattr(download, "cached_download", lambda *a, **k: None)
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path / "hub"))
    monkeypatch.setattr(torch.hub, "set_dir", lambda path: None)

    app = Barbet()
    with pytest.raises(ValueError, match="ESM layers"):
        app.download_models(models_dir=str(tmp_path), esm_layers="7")


def test_download_models_skips_cached_esm(tmp_path, monkeypatch):
    import torch
    import torchapp.download as download

    monkeypatch.setattr(download, "cached_download", lambda *a, **k: None)
    hub = tmp_path / "hub"
    checkpoints = hub / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "esm2_t6_8M_UR50D.pt").write_bytes(b"cached")
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(hub))
    monkeypatch.setattr(torch.hub, "set_dir", lambda path: None)
    monkeypatch.setattr(
        torch.hub,
        "download_url_to_file",
        lambda url, path: pytest.fail("should not download a cached model"),
    )

    app = Barbet()
    app.download_models(models_dir=str(tmp_path), esm_layers="6")


def test_marker_warning_is_silent_with_enough_markers():
    assert _marker_gene_warning("g", make_markers(n_bacteria=20), "bac120") is None
    assert _marker_gene_warning("g", make_markers(n_archaea=10), "ar53") is None


def test_marker_warning_for_sparse_bacterial_markers():
    warning = _marker_gene_warning("g", make_markers(n_bacteria=5), "bac120")
    assert "Only 5/120 (4.2%) bacterial marker genes" in warning
    assert "may be unreliable" in warning


def test_marker_warning_for_sparse_archaeal_markers():
    warning = _marker_gene_warning("g", make_markers(n_archaea=3), "ar53")
    assert "Only 3/53 (5.7%) archaeal marker genes" in warning


def test_marker_warning_for_no_markers():
    warning = _marker_gene_warning("g", make_markers(), "bac120")
    assert "No bacterial marker genes" in warning
    assert "unreliable or skipped" in warning


def test_marker_warning_boundary():
    # 12/120 is exactly 10%, so no warning; 11/120 is below the threshold.
    assert _marker_gene_warning("g", make_markers(n_bacteria=12), "bac120") is None
    assert _marker_gene_warning("g", make_markers(n_bacteria=11), "bac120") is not None
