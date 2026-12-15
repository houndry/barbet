import pytest
import torch
from barbet.embedding import Embedding, resolve_embedding_batch_size


class DummyEmbedding(Embedding):
    def setup(self):
        self.size = 26
        self.max_length = 12
        self.overlap:int=4

    def embed(self, seq: str) -> str:
        tensor = torch.zeros( (len(seq), self.size) )
        for i, chararacter in enumerate(seq):
            tensor[i, ord(chararacter) - ord('A')] = 1
        return tensor


def test_embedding_short():
    embedding = DummyEmbedding()
    embedding.setup()
    assert embedding.embed('ABC').shape == (3, 26)
    assert embedding('ABC').shape == (26,)
    assert embedding('ABBC').argmax() == 1


def test_embedding_long():
    embedding = DummyEmbedding()
    embedding.setup()
    assert embedding.embed('ABC'*10).shape == (30, 26)
    assert embedding('ABC'*10).shape == (26,)
    assert embedding('ABBC'*10).argmax() == 1

    abc = embedding('ABC'*10)
    abbc = embedding('ABBC'*10)

    embedding.max_length = None
    assert embedding.embed('ABC'*10).shape == (30, 26)
    assert embedding('ABC'*10).shape == (26,)
    assert embedding('ABBC'*10).argmax() == 1
    assert (abc == embedding('ABC'*10)).all()
    assert (abbc == embedding('ABBC'*10)).all()

class TrackingEmbedding(DummyEmbedding):
    def setup(self):
        super().setup()
        self.batch_calls = []

    def embed_batch(self, seqs):
        self.batch_calls.append(list(seqs))
        return super().embed_batch(seqs)


def test_embedding_batch_short_sequences():
    embedding = TrackingEmbedding()
    embedding.setup()
    seqs = ["ABC", "ABBC", "ACDE"]

    batched = embedding.__call_batch__(seqs)

    assert embedding.batch_calls == [seqs]
    for seq, vector in zip(seqs, batched):
        assert torch.allclose(vector, embedding(seq))


def test_embedding_batch_long_fallback():
    embedding = TrackingEmbedding()
    embedding.setup()
    seqs = ["ABC" * 10, "ABBC" * 10, "ABC"]

    batched = embedding.__call_batch__(seqs)

    assert embedding.batch_calls == [["ABC"]]
    for seq, vector in zip(seqs, batched):
        assert torch.allclose(vector, embedding(seq))


def test_build_gene_array_batches(tmp_path):
    import io
    import tarfile
    import numpy as np

    tar_path = tmp_path / "markers.faa.tar.gz"
    data = b">a\nABC\n>b\nABBC\n>c\nACDE\n"
    with tarfile.open(tar_path, "w:gz") as tar:
        info = tarfile.TarInfo("PF00001.faa")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    output_dir = tmp_path / "out"
    embedding = TrackingEmbedding()
    embedding.build_gene_array(
        marker_genes=tar_path,
        family_index=0,
        output_dir=output_dir,
        batch_size=2,
        max_length=12,
    )

    assert embedding.batch_calls == [["ABC", "ABBC"], ["ACDE"]]

    sequences = ["ABC", "ABBC", "ACDE"]
    expected = np.stack([embedding(seq).numpy() for seq in sequences]).astype("float16")
    array = np.memmap(output_dir / "0.npy", dtype="float16", mode="r", shape=(3, 26))
    assert array.shape == (3, 26)
    assert np.allclose(array, expected)


def test_embedding_batch_groups_by_length():
    embedding = TrackingEmbedding()
    embedding.setup()
    embedding.max_length = 1000
    seqs = ["A" * 5, "B" * 100, "C" * 6, "D" * 101]

    batched = embedding.__call_batch__(seqs)

    assert embedding.batch_calls == [
        ["AAAAA", "CCCCCC"],
        ["B" * 100, "D" * 101],
    ]
    for seq, vector in zip(seqs, batched):
        assert torch.allclose(vector, embedding(seq))


@pytest.mark.parametrize(
    "requested,layers,cuda,expected",
    [
        ("auto", 6, False, 1),
        ("auto", None, False, 1),
        ("auto", 6, True, 16),
        ("auto", 12, True, 16),
        ("auto", 30, True, 16),
        ("auto", 33, True, 8),
        ("auto", 36, True, 2),
        ("auto", 48, True, 1),
        ("auto", "33", True, 8),
        ("auto", None, True, 1),
        (8, 6, True, 8),
        ("8", 6, True, 8),
    ],
)
def test_resolve_embedding_batch_size(requested, layers, cuda, expected):
    assert (
        resolve_embedding_batch_size(requested, layers=layers, cuda=cuda) == expected
    )


@pytest.mark.parametrize("requested", ["0", "-1", "nope", 0, -1, None])
def test_resolve_embedding_batch_size_invalid(requested):
    with pytest.raises(ValueError):
        resolve_embedding_batch_size(requested)


class FlakyEmbedding(TrackingEmbedding):
    def setup(self):
        super().setup()
        self.attempts = []

    def embed_batch(self, seqs):
        self.attempts.append(len(seqs))
        if len(seqs) > 1:
            raise RuntimeError("simulated OOM")
        return super().embed_batch(seqs)


def test_build_gene_array_backs_off_batch_size(tmp_path):
    import io
    import tarfile
    import numpy as np

    tar_path = tmp_path / "markers.faa.tar.gz"
    sequences = ["AAAAA", "BBBBB", "CCCCC", "DDDDD", "EEEEE", "FFFFF", "GGGGG", "HHHHH"]
    data = "".join(
        f">{index}\n{sequence}\n" for index, sequence in enumerate(sequences)
    ).encode("ascii")
    with tarfile.open(tar_path, "w:gz") as tar:
        info = tarfile.TarInfo("PF00001.faa")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    output_dir = tmp_path / "out"
    embedding = FlakyEmbedding()
    embedding.build_gene_array(
        marker_genes=tar_path,
        family_index=0,
        output_dir=output_dir,
        batch_size=4,
        max_length=100,
    )

    assert embedding.attempts == [4, 2, 1, 1]
    assert "Reducing embedding batch size" in (output_dir / "0-errors.txt").read_text()

    expected = np.stack([embedding(seq).numpy() for seq in sequences]).astype("float16")
    array = np.memmap(
        output_dir / "0.npy", dtype="float16", mode="r", shape=(8, 26)
    )
    assert np.allclose(array, expected)
