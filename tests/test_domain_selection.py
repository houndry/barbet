import pytest

from barbet.apps import (
    Barbet,
    _detect_domain_from_markers,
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
