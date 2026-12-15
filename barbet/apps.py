import os
import sys
import logging
from typing import TYPE_CHECKING
from pathlib import Path
from enum import Enum
from collections import defaultdict
from collections.abc import Mapping
import time
from rich.console import Console
from rich.progress import (
    Progress,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from torchapp import TorchApp, Param, method, main, tool

from .output import print_polars_df
from .logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import Iterable
    from torchmetrics import Metric
    from hierarchicalsoftmax import SoftmaxNode
    from torch import nn
    import lightning as L

    # import pandas as pd
    import polars as pl


def resolve_output_path(
    path: Path | str | bool, output_dir: Path, default_name: str
) -> Path:
    """
    Resolves the path of an optional output file and creates its parent directory.

    - True, 'true' or '1' gives `output_dir / default_name`.
    - An existing directory gives `path / default_name`.
    - A bare filename (e.g. 'predictions.tsv') is placed in `output_dir`.
    - Any other path is used as given.
    """
    if isinstance(path, bool) or str(path).lower() in ("true", "1"):
        resolved = Path(output_dir) / default_name
    else:
        resolved = Path(path)
        if resolved.is_dir():
            resolved = resolved / default_name
        elif not resolved.is_absolute() and len(resolved.parts) == 1:
            resolved = Path(output_dir) / resolved

    resolved.parent.mkdir(exist_ok=True, parents=True)
    return resolved


class ImageFormat(str, Enum):
    """The image format to use for the output images."""

    NONE = ""
    PNG = "png"
    JPG = "jpg"
    SVG = "svg"
    PDF = "pdf"
    DOT = "dot"

    def __str__(self):
        return self.value

    def __bool__(self) -> bool:
        """Returns True if the image format is not empty."""
        return self.value != ""


console = Console()

# DataLoader worker processes on macOS can deadlock at interpreter shutdown in
# CPython 3.12's multiprocessing resource tracker (after predictions complete).
# Use in-process loading by default on macOS; users can opt back in with the
# dataloader-workers/num-workers option.
DEFAULT_DATALOADER_WORKERS = 0 if sys.platform == "darwin" else 4


# Standard checkpoints, as distributed on figshare:
# https://figshare.unimelb.edu.au/articles/dataset/Trained_weights_for_Barbet/
# DOI: https://doi.org/10.26188/29578964
STANDARD_CHECKPOINTS = {
    "barbet-ar53-ESM12-base.ckpt": "https://figshare.unimelb.edu.au/ndownloader/files/56332157",
    "barbet-ar53-ESM12-large.ckpt": "https://figshare.unimelb.edu.au/ndownloader/files/56332160",
    "barbet-bac120-ESM6-base.ckpt": "https://figshare.unimelb.edu.au/ndownloader/files/56307671",
    "barbet-bac120-ESM6-large.ckpt": "https://figshare.unimelb.edu.au/ndownloader/files/56307647",
}


MARKER_DATABASES = {
    "Pfam-A.hmm": "https://data.ace.uq.edu.au/public/gtdbtk/release95/markers/pfam/Pfam-A.hmm",
    "tigrfam.hmm": "https://data.ace.uq.edu.au/public/gtdbtk/release95/markers/tigrfam/tigrfam.hmm",
}


def _standard_checkpoint_filename(domain: str, large: bool) -> str:
    esm = "ESM12" if domain == "ar53" else "ESM6"
    size = "large" if large else "base"
    return f"barbet-{domain}-{esm}-{size}.ckpt"


def _models_dir() -> Path | None:
    """Directory of pre-downloaded standard files, from ``$BARBET_MODELS_DIR``."""
    models_dir = os.environ.get("BARBET_MODELS_DIR")
    if not models_dir:
        return None
    path = Path(models_dir).expanduser()
    return path if path.is_dir() else None


def _models_dir_file(filename: str) -> Path | None:
    """A pre-downloaded standard file from the models directory, if present."""
    models_dir = _models_dir()
    if models_dir is None:
        return None
    candidate = models_dir / filename
    return candidate if candidate.is_file() else None


def _validate_domain_flags(archaea: bool, bacteria: bool) -> None:
    if archaea and bacteria:
        raise ValueError("--archaea and --bacteria are mutually exclusive.")


def _matched_marker_ids(marker_paths) -> set[str]:
    """The distinct GTDB marker IDs represented by the marker FASTA files."""
    return {Path(path).stem.rsplit(".", 1)[0] for path in marker_paths}


# Warn when a genome matches less than this percentage of the selected marker
# set. Predictions with very few markers are unreliable.
MIN_MARKER_PERCENTAGE = 10.0


def _marker_gene_warning(
    genome_id: str,
    markers: Mapping,
    domain: str,
) -> str | None:
    """A warning message if too few markers of the selected domain were found."""
    from barbet.markers import AR53_MARKERS, BAC120_MARKERS

    if domain == "ar53":
        marker_set = AR53_MARKERS
        domain_name = "archaeal"
    else:
        marker_set = BAC120_MARKERS
        domain_name = "bacterial"

    matched = len(_matched_marker_ids(markers.get(domain, [])))
    total = len(marker_set)
    percentage = 100.0 * matched / total

    if matched == 0:
        return (
            f"No {domain_name} marker genes were found for '{genome_id}'. "
            "Classification will likely be unreliable or skipped."
        )
    if percentage < MIN_MARKER_PERCENTAGE:
        return (
            f"Only {matched}/{total} ({percentage:.1f}%) {domain_name} marker "
            f"genes were found for '{genome_id}'; classification may be unreliable."
        )
    return None


def _detect_domain_from_markers(markers: Mapping) -> str:
    """
    Infer ``bac120`` or ``ar53`` from the matched marker genes.

    As in GTDB-Tk, the comparison uses the percentage of each marker set that
    matched, not the raw count, because the bacterial set has 120 markers and
    the archaeal set has 53.
    """
    from barbet.markers import AR53_MARKERS, BAC120_MARKERS

    bacterial_markers = _matched_marker_ids(markers.get("bac120", []))
    archaeal_markers = _matched_marker_ids(markers.get("ar53", []))
    bacterial_percentage = 100.0 * len(bacterial_markers) / len(BAC120_MARKERS)
    archaeal_percentage = 100.0 * len(archaeal_markers) / len(AR53_MARKERS)

    return "ar53" if archaeal_percentage > bacterial_percentage else "bac120"


def _resolve_auto_domain(markers_gene_map: Mapping) -> str:
    """Infer the domain for a run, which must contain a single domain."""
    genome_domains = {
        genome_id: _detect_domain_from_markers(markers)
        for genome_id, markers in markers_gene_map.items()
    }
    domains = set(genome_domains.values())
    if len(domains) > 1:
        counts = {
            domain: sum(1 for value in genome_domains.values() if value == domain)
            for domain in domains
        }
        summary = ", ".join(
            f"{domain}: {count}" for domain, count in sorted(counts.items())
        )
        raise ValueError(
            "Input contains both archaeal and bacterial genomes "
            f"({summary}). Run each domain separately, or force one model "
            "with --archaea/--bacteria."
        )
    return next(iter(domains), "bac120")


def _taxonomic_lineage(node) -> tuple[str, ...]:
    """The complete taxonomic lineage of a node, from the root to the node."""
    return tuple(str(ancestor.name) for ancestor in node.path)


def _classifier_lineages(tree) -> dict[int, tuple[str, ...]]:
    """
    Map each hierarchical-softmax output row to its complete taxonomic lineage.

    Nodes that are skipped in the softmax layer (for example, a node with no
    siblings) have no output row and are omitted.
    """
    if hasattr(tree, "set_indexes_if_unset"):
        tree.set_indexes_if_unset()

    index_to_lineage = {}
    lineage_to_index = {}
    for node in tree.descendants:
        index = getattr(node, "index_in_softmax_layer", None)
        if index is None:
            continue
        index = int(index)
        if index in index_to_lineage:
            raise ValueError(
                f"Classification tree has more than one output row with index {index}."
            )
        lineage = _taxonomic_lineage(node)
        if lineage in lineage_to_index:
            raise ValueError(
                "Classification tree has duplicate taxonomic lineages: "
                f"{' > '.join(lineage)} (rows {lineage_to_index[lineage]} and {index})."
            )
        index_to_lineage[index] = lineage
        lineage_to_index[lineage] = index

    return index_to_lineage


def _checkpoint_hyperparameters(checkpoint):
    if checkpoint is None:
        return None
    if isinstance(checkpoint, Mapping):
        for key in ("hyper_parameters", "hparams"):
            if key in checkpoint:
                return checkpoint[key]
    for key in ("hyper_parameters", "hparams"):
        value = getattr(checkpoint, key, None)
        if value is not None:
            return value
    return None


def _classification_tree_from_checkpoint(checkpoint):
    """Find the classification tree stored in a Lightning checkpoint, if any."""
    hyperparameters = _checkpoint_hyperparameters(checkpoint)
    if hyperparameters is not None:
        if isinstance(hyperparameters, Mapping):
            tree = hyperparameters.get("classification_tree")
        else:
            tree = getattr(hyperparameters, "classification_tree", None)
        if tree is not None:
            return tree

    # Fall back to a checkpoint that contains a serialized model.
    if isinstance(checkpoint, Mapping):
        model = checkpoint.get("model")
    else:
        model = getattr(checkpoint, "model", None)
    if model is not None:
        from torch import nn

        if isinstance(model, nn.Module):
            return getattr(model, "classification_tree", None)
    return None


class Barbet(TorchApp):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if hasattr(self, "main_app") and hasattr(self.main_app, "info"):
            self.main_app.info.context_settings = {
                "help_option_names": ["-h", "--help"]
            }
        if hasattr(self, "tools_app") and hasattr(self.tools_app, "info"):
            self.tools_app.info.context_settings = {
                "help_option_names": ["-h", "--help"]
            }

    @property
    def logger(self) -> logging.Logger:
        if not hasattr(self, "_logger") or self._logger is None:
            output_dir = getattr(self, "output_dir", Path("output"))
            self._logger = setup_logger(output_dir)
        return self._logger

    @logger.setter
    def logger(self, logger: logging.Logger) -> None:
        self._logger = logger

    @method
    def setup(
        self,
        memmap: str = None,
        memmap_index: str = None,
        treedict: str = None,
        stack_size: int = 32,
        in_memory: bool = False,
        tip_alpha: float = None,
    ) -> None:
        if not treedict:
            raise ValueError("treedict is required")
        if not memmap:
            raise ValueError("memmap is required")
        if not memmap_index:
            raise ValueError("memmap_index is required")

        from hierarchicalsoftmax import TreeDict
        import numpy as np
        from barbet.data import read_memmap

        self.stack_size = stack_size

        self.logger.info(f"Loading treedict {treedict}")
        individual_treedict = TreeDict.load(treedict)
        self.treedict = TreeDict(
            classification_tree=individual_treedict.classification_tree
        )

        # Sets the loss weighting for the tips
        if tip_alpha:
            for tip in self.treedict.classification_tree.leaves:
                tip.parent.alpha = tip_alpha

        self.logger.info("Loading memmap")
        self.accession_to_array_index = defaultdict(list)
        with open(memmap_index) as f:
            for key_index, key in enumerate(f):
                key = key.strip()
                accession = key.strip().split("/")[0]

                if len(self.accession_to_array_index[accession]) == 0:
                    self.treedict[accession] = individual_treedict[key]

                self.accession_to_array_index[accession].append(key_index)
        count = key_index + 1
        self.array = read_memmap(memmap, count)

        # If there's enough memory, then read into RAM
        if in_memory:
            self.array = np.array(self.array)

        self.classification_tree = self.treedict.classification_tree
        assert self.classification_tree is not None

        # Get list of gene families
        family_ids = set()
        for accession in self.treedict:
            gene_id = accession.split("/")[-1]
            family_ids.add(gene_id)

    @method
    def model(
        self,
        features: int = 768,
        intermediate_layers: int = 2,
        growth_factor: float = 2.0,
        attention_size: int = 512,
    ) -> "nn.Module":
        from barbet.models import BarbetModel

        return BarbetModel(
            classification_tree=self.classification_tree,
            features=features,
            intermediate_layers=intermediate_layers,
            growth_factor=growth_factor,
            attention_size=attention_size,
        )

    @method
    def loss_function(self):
        from hierarchicalsoftmax import HierarchicalSoftmaxLoss

        return HierarchicalSoftmaxLoss(root=self.classification_tree)

    @method
    def metrics(self) -> "list[tuple[str,Metric]]":
        from hierarchicalsoftmax.metrics import RankAccuracyTorchMetric
        from barbet.data import RANKS

        rank_accuracy = RankAccuracyTorchMetric(
            root=self.classification_tree,
            ranks={1 + i: rank for i, rank in enumerate(RANKS)},
        )

        return [("rank_accuracy", rank_accuracy)]

    @method
    def data(
        self,
        max_items: int = 0,
        num_workers: int = DEFAULT_DATALOADER_WORKERS,
        validation_partition: int = 0,
        batch_size: int = 4,
        test_partition: int = -1,
        train_all: bool = False,
    ) -> "Iterable|L.LightningDataModule":
        from barbet.data import BarbetDataModule

        return BarbetDataModule(
            array=self.array,
            accession_to_array_index=self.accession_to_array_index,
            treedict=self.treedict,
            max_items=max_items,
            batch_size=batch_size,
            num_workers=num_workers,
            validation_partition=validation_partition,
            test_partition=test_partition,
            stack_size=self.stack_size,
            train_all=train_all,
        )

    @method
    def module_class(self):
        from .modules import BarbetLightningModule

        return BarbetLightningModule

    @method
    def extra_hyperparameters(self, embedding_model: str = "") -> dict:
        """Extra hyperparameters to save with the module."""
        assert embedding_model, "Please provide an embedding model."
        from barbet.embeddings.esm import ESMEmbedding

        embedding_model = embedding_model.lower()
        if embedding_model.startswith("esm"):
            layers = embedding_model[3:].strip()
            embedding_model = ESMEmbedding()
            embedding_model.setup(layers=layers)
        else:
            raise ValueError(f"Cannot understand embedding model: {embedding_model}")

        return dict(
            embedding_model=embedding_model,
            classification_tree=self.treedict.classification_tree,
            stack_size=self.stack_size,
        )

    @method
    def prediction_dataloader(
        self,
        module,
        genome_path: Path,
        markers: dict[str, str],
        batch_size: int = Param(
            64, help="The batch size for the prediction dataloader."
        ),
        cpus: int = Param(
            1,
            param_decls=["--cpus", "-c"],
            help="The number of CPUs to use for the prediction dataloader.",
        ),
        dataloader_workers: int = Param(
            DEFAULT_DATALOADER_WORKERS,
            help="The number of workers to use for the dataloader.",
        ),
        embedding_batch_size: str = Param(
            "auto",
            help="Maximum number of marker sequences to embed per ESM forward pass. 'auto' selects a device/model default; sequences are grouped by length.",
        ),
        repeats: int = Param(
            2,
            help="The minimum number of times to use each protein embedding in the prediction.",
        ),
        genome_idx: int = Param(1, hidden=True),
        total_genomes: int = Param(1, hidden=True),
        **kwargs,
    ) -> "Iterable":
        import torch
        import numpy as np
        from torch.utils.data import DataLoader
        from barbet.data import BarbetPredictionDataset

        # Set PyTorch thread limits
        torch.set_num_threads(cpus)

        # Get hyperparameters from checkpoint
        stack_size = module.hparams.get("stack_size", 32)
        self.classification_tree = module.hparams.classification_tree

        # extract domain from the model
        domain = "ar53" if self.classification_tree.name == "d__Archaea" else "bac120"

        #######################
        # Create Embeddings
        #######################
        embeddings = []
        accessions = []

        fastas = sorted(
            markers[domain]
        )  # sort for determinism independent of HMMER output order
        pct = (genome_idx / total_genomes) * 100 if total_genomes else 100.0
        description = (
            f"[cyan]Embedding ({genome_idx:,}/{total_genomes:,} genomes, {pct:.1f}%)..."
        )

        embedding_model = module.hparams.embedding_model
        from barbet.embedding import resolve_embedding_batch_size

        embedding_batch_size = resolve_embedding_batch_size(
            embedding_batch_size, layers=getattr(embedding_model, "layers", None)
        )
        self.logger.info(f"Embedding batch size: {embedding_batch_size}")
        pending = []

        def flush_embeddings():
            nonlocal embedding_batch_size
            if not pending:
                return

            seqs = [seq for _, seq in pending]
            try:
                vectors = embedding_model.__call_batch__(seqs)
                if len(vectors) != len(seqs):
                    raise RuntimeError(
                        f"Expected {len(seqs)} embeddings, got {len(vectors)}"
                    )
            except Exception as err:
                self.logger.warning(
                    f"Batch embedding failed for {len(seqs)} sequences: {err}"
                )
                if embedding_batch_size > 1:
                    previous_batch_size = embedding_batch_size
                    embedding_batch_size = max(1, len(seqs) // 2)
                    self.logger.warning(
                        f"Reducing embedding batch size from "
                        f"{previous_batch_size} to {embedding_batch_size} "
                        "after batch failure."
                    )
                vectors = [embedding_model(seq) for seq in seqs]

            for (fasta, seq), vector in zip(pending, vectors):
                if vector is not None and not torch.isnan(vector).any():
                    vector = vector.cpu().detach().clone().numpy()
                    embeddings.append(vector)

                    gene_family_id = fasta.stem
                    accession = f"{genome_path.name}/{gene_family_id}"
                    accessions.append(accession)

                del vector

            pending.clear()

        with Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        ) as progress:
            task = progress.add_task(description, total=len(fastas))
            for fasta in fastas:
                # read the fasta file sequence remove the header
                fasta = Path(fasta)
                seq = fasta.read_text().split("\n")[1]

                pending.append((fasta, seq))
                if len(pending) >= embedding_batch_size:
                    flush_embeddings()

                progress.advance(task)

            flush_embeddings()

        embeddings = np.asarray(embeddings).astype(np.float16)

        self.prediction_dataset = BarbetPredictionDataset(
            array=embeddings,
            accessions=accessions,
            stack_size=stack_size,
            repeats=repeats,
            seed=42,
        )
        dataloader = DataLoader(
            self.prediction_dataset,
            batch_size=batch_size,
            num_workers=dataloader_workers,
            shuffle=False,
        )

        return dataloader

    def node_to_str(self, node: "SoftmaxNode") -> str:
        """
        Converts the node to a string
        """
        return str(node).split(",")[-1].strip()

    @main(
        "load_checkpoint",
        "prediction_trainer",
        "prediction_dataloader",
    )
    def predict(
        self,
        input: list[Path] = Param(
            default=...,
            param_decls=["--input", "-i"],
            help="FASTA files, directories of FASTA files, or a TSV file (columns: fasta_path, [genome_id], [translation_table]). Requires genomes to be in individual FASTA file.",
        ),
        output_dir: Path = Param(
            default="output",
            param_decls=["--output-dir", "-o"],
            help="A path to the output directory.",
        ),
        predictions_file: Path = Param(
            default=None, help="A path to output the results as a TSV file."
        ),
        rm_intermediate: bool = Param(
            default=False,
            help="If set, remove the intermediate results directory after processing.",
        ),
        cpus: int = Param(
            default=1, param_decls=["--cpus", "-c"], help="The number of CPUs to use."
        ),
        pfam_db: str = Param(
            default=MARKER_DATABASES["Pfam-A.hmm"],
            help="The Pfam database to use.",
        ),
        tigr_db: str = Param(
            default=MARKER_DATABASES["tigrfam.hmm"],
            help="The TIGRFAM database to use.",
        ),
        top_predictions_file: Path = Param(
            default="barbet-top-predictions.tsv",
            help=(
                "A path to output the top N predictions per rank as a TSV file. "
                "A bare filename is placed in --output-dir and a directory gets 'barbet-top-predictions.tsv'."
            ),
        ),
        num_predictions: int = Param(
            default=3,
            help="The number of top predictions per rank to output.",
        ),
        global_predictions: bool = Param(
            default=False,
            help=(
                "When set, the top N taxa at each rank are chosen globally across the entire "
                "taxonomy (not just within the children of the greedy top-1 parent). "
                "Taxa that are the only child of their parent are ranked with their parent's probability. "
                "Output columns change to joint_probability, local_probability, prediction_number, "
                "and in_predicted_lineage."
            ),
        ),
        context_vectors_file: Path = Param(
            default=None,
            help=(
                "A path to output the N-dimensional mean-pooled context vectors per genome as a TSV file "
                "(gzipped if the path ends in '.gz'). A bare filename is placed in --output-dir and a "
                "directory gets 'barbet-context-vectors.tsv'."
            ),
        ),
        **kwargs,
    ):
        """Barbet is a tool for assigning taxonomic labels to genomes using Machine Learning."""
        start_time = time.perf_counter()
        self.start_time = start_time
        self.output_dir = Path(output_dir)
        self.logger = setup_logger(self.output_dir)

        archaea = bool(kwargs.get("archaea", False))
        bacteria = bool(kwargs.get("bacteria", False))
        _validate_domain_flags(archaea, bacteria)

        # import pandas as pd
        import polars as pl
        from itertools import chain
        from barbet.markers import extract_markers_genes

        # Get list of files & metadata
        files = []
        genome_id_map = {}  # str(file_path) -> genome_id
        translation_tables = {}  # genome_id -> translation_table (int)

        if isinstance(input, (str, Path)):
            input = [Path(input)]
        else:
            input = [Path(p) for p in input]

        assert len(input) > 0, "No input files provided."

        def _is_tsv_file(p: Path) -> bool:
            if not p.is_file():
                return False
            if p.suffix.lower() in (".tsv", ".tab"):
                return True
            if p.suffix.lower() in (".fa", ".fasta", ".fna", ".gz"):
                return False
            try:
                with open(p, "r", encoding="utf-8") as f:
                    first_line = f.readline()
                    if (
                        first_line
                        and not first_line.startswith(">")
                        and "\t" in first_line
                    ):
                        return True
            except Exception:
                pass
            return False

        if len(input) == 1 and _is_tsv_file(input[0]):
            tsv_path = input[0]
            with open(tsv_path, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f, start=1):
                    line_str = line.strip()
                    if not line_str or line_str.startswith("#"):
                        continue
                    parts = [p.strip() for p in line_str.split("\t")]
                    if not parts or not parts[0]:
                        continue

                    fasta_str = parts[0]
                    fasta_path = Path(fasta_str)

                    # Skip header line if col1 looks like header and file doesn't exist
                    if line_idx == 1 and not fasta_path.exists():
                        col1_lower = fasta_str.lower()
                        if (
                            col1_lower
                            in (
                                "path",
                                "fasta",
                                "fasta_path",
                                "file",
                                "genome_path",
                                "genome",
                            )
                            or "fasta" in col1_lower
                            or "path" in col1_lower
                        ):
                            continue

                    if not fasta_path.exists():
                        raise FileNotFoundError(
                            f"FASTA file specified in TSV does not exist: {fasta_str}"
                        )

                    files.append(fasta_path)

                    col2 = parts[1] if len(parts) > 1 and parts[1] else None
                    gid = col2 if col2 else fasta_path.name
                    genome_id_map[str(fasta_path)] = gid

                    if len(parts) > 2 and parts[2]:
                        raw_tt = parts[2]
                        try:
                            tt = int(raw_tt)
                        except ValueError:
                            raise ValueError(
                                f"Invalid translation table '{raw_tt}' at line {line_idx} in {tsv_path}. Must be 4, 11, or 25."
                            )
                        if tt not in (4, 11, 25):
                            raise ValueError(
                                f"Invalid translation table '{tt}' at line {line_idx} in {tsv_path}. Must be either 4, 11, or 25."
                            )
                        translation_tables[gid] = tt
        else:
            for path in input:
                if path.is_dir():
                    for file in chain(
                        path.rglob("*.fa"),
                        path.rglob("*.fasta"),
                        path.rglob("*.fna"),
                        path.rglob("*.fa.gz"),
                        path.rglob("*.fasta.gz"),
                        path.rglob("*.fna.gz"),
                    ):
                        files.append(file)
                        genome_id_map[str(file)] = file.name
                elif path.is_file():
                    files.append(path)
                    genome_id_map[str(path)] = path.name

        # Check if any files were found
        if len(files) == 0:
            raise ValueError(
                f"No files found in {input}. Please provide a directory, a list of files, or a TSV file."
            )

        # Check if output directory exists
        predictions_file = predictions_file or self.output_dir / "barbet-predictions.tsv"
        predictions_file = Path(predictions_file)
        predictions_file.parent.mkdir(exist_ok=True, parents=True)
        self.logger.info(
            f"Writing results for {len(files)} genome{'s' if len(files) > 1 else ''} to '{predictions_file}'"
        )

        results_dir = self.output_dir / "results"
        results_dir.mkdir(exist_ok=True, parents=True)

        ####################
        # Extract single copy marker genes
        ####################
        start_time_markers = time.perf_counter()
        markers_gene_map = extract_markers_genes(
            genomes={genome_id_map[str(file)]: str(file) for file in files},
            out_dir=str(results_dir),
            cpus=cpus,
            force=True,
            pfam_db=self.process_location(_models_dir_file("Pfam-A.hmm") or pfam_db),
            tigr_db=self.process_location(_models_dir_file("tigrfam.hmm") or tigr_db),
            translation_tables=translation_tables if translation_tables else None,
        )
        extract_markers_time = time.perf_counter() - start_time_markers
        self.logger.info(
            f"Total time to extract and identify marker genes: {extract_markers_time:.2f} seconds"
        )

        # Choose the model domain unless an explicit checkpoint or override is given.
        checkpoint_override = kwargs.get("checkpoint")
        if not checkpoint_override:
            if archaea:
                self._prediction_domain = "ar53"
            elif bacteria:
                self._prediction_domain = "bac120"
            else:
                self._prediction_domain = _resolve_auto_domain(markers_gene_map)
                domain_name = (
                    "archaeal" if self._prediction_domain == "ar53" else "bacterial"
                )
                self.logger.info(f"Inferred {domain_name} domain from marker genes.")

        # Load the model
        module = self.load_checkpoint(**kwargs)
        model_domain = (
            "ar53"
            if module.hparams.classification_tree.name == "d__Archaea"
            else "bac120"
        )
        if not checkpoint_override and model_domain != self._prediction_domain:
            raise ValueError(
                f"Checkpoint domain '{model_domain}' does not match the "
                f"detected domain '{self._prediction_domain}'."
            )
        for genome_id, markers in markers_gene_map.items():
            warning = _marker_gene_warning(genome_id, markers, model_domain)
            if warning:
                self.logger.warning(warning)
        trainer = self.prediction_trainer(module, **kwargs)

        # Make predictions for each file
        total_df = None
        total_genomes = len(markers_gene_map)
        kwargs_dataloader = dict(kwargs)
        kwargs_dataloader.pop("genome_idx", None)
        kwargs_dataloader.pop("total_genomes", None)

        stack_size = module.hparams.get("stack_size", 32)
        repeats = kwargs.get("repeats", 2)
        batch_size = kwargs.get("batch_size", 64)
        dataloader_workers = kwargs.get(
            "dataloader_workers", DEFAULT_DATALOADER_WORKERS
        )
        if dataloader_workers > 0 and sys.platform == "darwin":
            self.logger.warning(
                "DataLoader worker processes can hang at exit on macOS "
                "(CPython multiprocessing resource tracker bug). "
                "Use --dataloader-workers 0 if the command does not return."
            )

        start_time_embed_classify = time.perf_counter()

        all_embeddings_list = []
        all_accessions = []

        for idx, (gid, maker_genes) in enumerate(markers_gene_map.items(), start=1):
            genome_path = Path(gid)
            self.prediction_dataloader(
                module,
                genome_path,
                maker_genes,
                cpus=cpus,
                genome_idx=idx,
                total_genomes=total_genomes,
                **kwargs_dataloader,
            )
            if len(self.prediction_dataset.array) > 0:
                all_embeddings_list.append(self.prediction_dataset.array)
                all_accessions.extend(self.prediction_dataset.accessions)

        if all_embeddings_list:
            import numpy as np
            from torch.utils.data import DataLoader
            from barbet.data import BarbetPredictionDataset

            all_embeddings_arr = np.concatenate(all_embeddings_list, axis=0)
            self.prediction_dataset = BarbetPredictionDataset(
                array=all_embeddings_arr,
                accessions=all_accessions,
                stack_size=stack_size,
                repeats=repeats,
                seed=42,
            )
            combined_dataloader = DataLoader(
                self.prediction_dataset,
                batch_size=batch_size,
                num_workers=dataloader_workers,
                shuffle=False,
            )
            names = [stack.genome for stack in self.prediction_dataset.stacks]
            # Top-N predictions need the full probability matrix to be retained after
            # inference; this does not change how barbet-predictions.tsv is calculated.
            save_ctx = bool(context_vectors_file)
            if global_predictions and not top_predictions_file:
                self.logger.warning(
                    "--global-predictions has no effect without --top-predictions-file."
                )
            module.setup_prediction(
                self,
                names,
                retain_probabilities=bool(top_predictions_file),
                save_context_vectors=save_ctx,
            )
            trainer.predict(module, dataloaders=combined_dataloader)
            total_df = module.results_df

            # Write the main results before the optional outputs so that they are kept if one of these fails
            if predictions_file:
                total_df.write_csv(predictions_file, separator="\t")
                self.logger.info(f"Saved to: '{predictions_file}'")

            if top_predictions_file:
                out_pred_path = resolve_output_path(
                    top_predictions_file, self.output_dir, "barbet-top-predictions.tsv"
                )
                top_preds_df = module.generate_top_predictions(
                    self,
                    num_predictions=num_predictions,
                    global_predictions=global_predictions,
                )
                top_preds_df.write_csv(out_pred_path, separator="\t")
                self.logger.info(f"Saved top predictions to: '{out_pred_path}'")

            if context_vectors_file:
                out_ctx_path = resolve_output_path(
                    context_vectors_file, self.output_dir, "barbet-context-vectors.tsv"
                )
                module.save_context_vectors_tsv(out_ctx_path)
                self.logger.info(f"Saved context vectors to: '{out_ctx_path}'")

        embed_classify_time = time.perf_counter() - start_time_embed_classify
        self.logger.info(
            f"Total time to embed and classify: {embed_classify_time:.2f} seconds"
        )

        if total_df is not None:
            print_polars_df(
                total_df[
                    [
                        "name",
                        "species_prediction",
                        "species_probability",
                    ]
                ],
                column_names=["Genome", "Species", "Probability"],
            )
        else:
            self.logger.warning("No predictions were generated.")

        if rm_intermediate and results_dir.exists():
            import shutil

            shutil.rmtree(results_dir)

        total_time = time.perf_counter() - start_time
        self.logger.info(f"Total time: {total_time:.2f} seconds")
        self.logger.info("Done")
        return total_df

    @tool(
        "load_checkpoint",
        "prediction_trainer",
        "prediction_dataloader_memmap",
    )
    def predict_memmap(
        self,
        predictions_file: Path = Param(
            default=None, help="A path to output the results as a TSV file."
        ),
        treedict: Path = Param(
            None, help="A path to a TreeDict with the ground truth lineage."
        ),
        probabilities: bool = Param(
            default=False,
            help="If True, include probabilities for all the nodes in the taxonomic tree.",
        ),
        context_vectors_file: Path = Param(
            default=None,
            help=(
                "A path to output the N-dimensional mean-pooled context vectors per genome as a TSV file "
                "(gzipped if the path ends in '.gz')."
            ),
        ),
        **kwargs,
    ):
        """Barbet is a tool for assigning taxonomic labels to genomes using Machine Learning."""
        start_time = time.perf_counter()
        self.start_time = start_time
        module = self.load_checkpoint(**kwargs)
        trainer = self.prediction_trainer(module, **kwargs)
        prediction_dataloader = self.prediction_dataloader_memmap(module, **kwargs)

        save_ctx = bool(context_vectors_file)
        module.setup_prediction(
            self,
            [stack.genome for stack in self.prediction_dataset.stacks],
            save_probabilities=probabilities,
            save_context_vectors=save_ctx,
        )
        trainer.predict(
            module, dataloaders=prediction_dataloader, return_predictions=False
        )
        results_df = module.results_df

        genome_name_set = set(results_df["name"].unique())

        if treedict is not None:
            from hierarchicalsoftmax import TreeDict
            from barbet.data import RANKS
            import polars as pl

            true_values = defaultdict(dict)

            self.logger.info(f"Adding true values from TreeDict '{treedict}'")
            treedict = TreeDict.load(treedict)

            # Get lineage to map
            for accession in track(treedict.keys()):
                genome_name = accession.split("/")[0]
                if genome_name in genome_name_set:
                    node = treedict.node(accession)
                    lineage = node.ancestors[1:] + (node,)
                    for rank, lineage_node in zip(RANKS, lineage):
                        true_values[rank][genome_name] = lineage_node.name.strip()

            for rank in RANKS:
                results_df = results_df.with_columns(
                    pl.col("name")
                    .map_elements(true_values[rank].get, return_dtype=pl.Utf8)
                    .alias(f"{rank}_true")
                )

        self.logger.info(f"Writing to '{predictions_file}'")
        predictions_file = Path(predictions_file)
        predictions_file.parent.mkdir(exist_ok=True, parents=True)
        results_df.write_csv(predictions_file, separator="\t")

        if context_vectors_file:
            out_ctx_path = resolve_output_path(
                context_vectors_file,
                getattr(self, "output_dir", Path("output")),
                "barbet-context-vectors.tsv",
            )
            module.save_context_vectors_tsv(out_ctx_path)
            self.logger.info(f"Saved context vectors to: '{out_ctx_path}'")

        total_time = time.perf_counter() - start_time
        self.logger.info(f"Total time: {total_time:.2f} seconds")
        self.logger.info("Done")

        return results_df

    @method
    def prediction_dataloader_memmap(
        self,
        module,
        memmap: Path = Param(
            None, help="A path to the memmap file containing the protein embeddings."
        ),
        memmap_index: Path = Param(
            None, help="A path to the memmap index file containing the accessions."
        ),
        batch_size: int = Param(
            64, help="The batch size for the prediction dataloader."
        ),
        num_workers: int = DEFAULT_DATALOADER_WORKERS,
        repeats: int = Param(
            2,
            help="The minimum number of times to use each protein embedding in the prediction.",
        ),
        genomes: Path = Param(
            None,
            help="A path to a text file with the accessions for the genome to use.",
        ),
        **kwargs,
    ) -> "Iterable":
        from barbet.data import read_memmap
        from torch.utils.data import DataLoader
        from barbet.data import BarbetPredictionDataset

        assert memmap is not None, "Please provide a path to the memmap file."
        assert memmap.exists(), f"Memmap file does not exist: {memmap}"
        assert memmap_index is not None, (
            "Please provide a path to the memmap index file."
        )
        assert memmap_index.exists(), (
            f"Memmap index file does not exist: {memmap_index}"
        )

        # Read the memmap array index
        self.logger.info(f"Reading memmap array index '{memmap_index}'")
        accessions = memmap_index.read_text().strip().split("\n")
        count = len(accessions)
        self.logger.info(f"Found {count} accessions")

        # Load the memmap array itself
        self.logger.info(f"Loading memmap array '{memmap}'")
        array = read_memmap(memmap, count)

        # Get hyperparameters from checkpoint
        self.classification_tree = module.hparams.classification_tree
        stack_size = module.hparams.get("stack_size", 32)

        # If treedict is provided, then we filter the accessions to only those that are in the treedict
        genome_filter = None
        if genomes:
            assert genomes.exists(), f"Genomes file does not exist: {genomes}"
            genome_filter = set(Path(genomes).read_text().strip().split("\n"))

        self.prediction_dataset = BarbetPredictionDataset(
            array=array,
            accessions=accessions,
            stack_size=stack_size,
            repeats=repeats,
            genome_filter=genome_filter,
            seed=42,
        )
        dataloader = DataLoader(
            self.prediction_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
        )

        return dataloader

    @method
    def monitor(
        self,
        train_all: bool = False,
        **kwargs,
    ) -> str:
        if train_all:
            return "valid_loss"
        return "genus"

    @tool
    def download_models(
        self,
        models_dir: Path = Param(
            None,
            help=(
                "Where to save the standard model files. Defaults to the "
                "BARBET_MODELS_DIR environment variable."
            ),
        ),
        force: bool = Param(
            False,
            help="Download files again even when they already exist.",
        ),
        esm_layers: str = Param(
            None,
            help=(
                "Also download the ESM2 model(s) used for embeddings, given as "
                "comma-separated layer counts, e.g. '6' or '6,12'."
            ),
        ),
        esm_hub_dir: Path = Param(
            None,
            help=(
                "Where to cache the ESM models. Defaults to the torch hub "
                "directory ($TORCH_HOME/hub)."
            ),
        ),
    ):
        """Download the standard Barbet checkpoints and GTDB marker databases."""
        from torchapp.download import cached_download

        target = models_dir or os.environ.get("BARBET_MODELS_DIR")
        if not target:
            raise ValueError(
                "Please set BARBET_MODELS_DIR or pass --models-dir to choose "
                "where to save the model files."
            )
        target = Path(target).expanduser()
        target.mkdir(parents=True, exist_ok=True)

        for filename, url in {**STANDARD_CHECKPOINTS, **MARKER_DATABASES}.items():
            path = target / filename
            cached_download(url, path, force=force)
            console.print(f"[green]{path}[/green]")

        console.print(
            f"[green]Standard model files are in '{target}'.[/green] "
            "Set BARBET_MODELS_DIR to this directory to use them automatically."
        )

        if esm_layers:
            self._download_esm_models(esm_layers, esm_hub_dir, force=force)

    def _download_esm_models(
        self, layers: str, hub_dir: Path | None, force: bool = False
    ) -> None:
        """Cache the ESM2 weights TorchApp/Barbet would otherwise fetch lazily."""
        import torch

        from .embeddings.esm import ESMLayers

        if hub_dir:
            torch.hub.set_dir(str(Path(hub_dir).expanduser()))
        checkpoints_dir = Path(torch.hub.get_dir()) / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        for raw in str(layers).replace(" ", "").split(","):
            if not raw:
                continue
            layer = ESMLayers.from_value(raw)
            if layer is None:
                choices = ", ".join(str(item) for item in ESMLayers)
                raise ValueError(
                    f"Cannot understand ESM layers '{raw}'. Choose from: {choices}."
                )
            name = layer.model_name()
            path = checkpoints_dir / f"{name}.pt"
            if path.is_file() and not force:
                console.print(f"[green]{path}[/green]")
                continue
            url = f"https://dl.fbaipublicfiles.com/fair-esm/models/{name}.pt"
            console.print(f"Downloading {url}")
            torch.hub.download_url_to_file(url, str(path))
            console.print(f"[green]{path}[/green]")

        torch_home = Path(torch.hub.get_dir()).parent
        console.print(
            f"[green]ESM models are cached in '{checkpoints_dir.parent}'.[/green] "
            f"Set TORCH_HOME='{torch_home}' to use them automatically."
        )

    def checkpoint(
        self,
        checkpoint: Path = Param(
            None,
            help="The path to a checkpoint file for the Barbet parameters. If not provided, then it will use a standard checkpoint.",
        ),
        large: bool = Param(
            False,
            help="Whether or not to use the large standard checkpoint of the Barbet parameters.",
        ),
        archaea: bool = Param(
            False,
            help=(
                "Force the archaeal model. By default the domain is inferred "
                "from the matched marker genes."
            ),
        ),
        bacteria: bool = Param(
            False,
            help=(
                "Force the bacterial model. By default the domain is inferred "
                "from the matched marker genes."
            ),
        ),
    ) -> str:
        if checkpoint:
            return checkpoint

        _validate_domain_flags(archaea, bacteria)
        domain = (
            "ar53"
            if archaea
            else "bac120"
            if bacteria
            else getattr(self, "_prediction_domain", "bac120")
        )

        filename = _standard_checkpoint_filename(domain, large)
        local = _models_dir_file(filename)
        if local is not None:
            return str(local)

        return STANDARD_CHECKPOINTS[filename]

    def transfer_pretrained_weights(
        self,
        model,
        pretrained_model_state,
        checkpoint=None,
        **kwargs,
    ):
        """
        Initialise a new Barbet model from a previous checkpoint.

        Compatible backbone parameters are copied directly. Hierarchical
        classifier rows are matched by their complete taxonomic lineage rather
        than by numerical index, so models trained on different GTDB releases
        can share weights for taxa whose lineage is unchanged. New or
        reclassified taxa keep their fresh initialisation.
        """
        import torch

        classifier_prefix = "classifier."
        pretrained_backbone = {}
        pretrained_classifier = {}
        for name, value in pretrained_model_state.items():
            if name.startswith(classifier_prefix):
                pretrained_classifier[name] = value
            else:
                pretrained_backbone[name] = value

        if not pretrained_classifier:
            raise ValueError(
                "Pretrained checkpoint does not contain any classifier parameters. "
                "It cannot be used to initialise a Barbet model."
            )

        model_state = model.state_dict()
        model_backbone = {
            name: value
            for name, value in model_state.items()
            if not name.startswith(classifier_prefix)
        }
        model_classifier = {
            name: value
            for name, value in model_state.items()
            if name.startswith(classifier_prefix)
        }

        # ------------------------------------------------------------
        # Validate the backbone architecture before loading anything
        # ------------------------------------------------------------
        missing = sorted(set(model_backbone) - set(pretrained_backbone))
        unexpected = sorted(set(pretrained_backbone) - set(model_backbone))
        if missing or unexpected:
            raise ValueError(
                "Pretrained checkpoint is incompatible with this model: "
                "the backbone architectures do not match. "
                f"Parameters missing from the checkpoint: {missing or 'none'}. "
                f"Parameters not present in this model: {unexpected or 'none'}."
            )

        for name, value in pretrained_backbone.items():
            target = model_backbone[name]
            if isinstance(target, torch.nn.parameter.UninitializedParameter):
                raise RuntimeError(
                    "Cannot transfer pretrained weights before the model's lazy "
                    "layers have been initialised. Run a dummy forward pass first."
                )
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    "Pretrained checkpoint is incompatible with this model: "
                    f"'{name}' has shape {tuple(value.shape)} in the checkpoint "
                    f"but shape {tuple(target.shape)} in this model."
                )

        if set(pretrained_classifier) != set(model_classifier):
            raise ValueError(
                "Pretrained checkpoint is incompatible with this model: "
                "the classifier architectures do not match. "
                f"Classifier parameters in the checkpoint: "
                f"{sorted(pretrained_classifier)}. "
                f"Classifier parameters in this model: {sorted(model_classifier)}."
            )

        for name, value in pretrained_classifier.items():
            target = model_classifier[name]
            if isinstance(target, torch.nn.parameter.UninitializedParameter):
                raise RuntimeError(
                    "Cannot transfer pretrained weights before the model's lazy "
                    "layers have been initialised. Run a dummy forward pass first."
                )
            if value.ndim != target.ndim or tuple(value.shape[1:]) != tuple(
                target.shape[1:]
            ):
                raise ValueError(
                    "Pretrained checkpoint is incompatible with this model: "
                    f"the classifier parameter '{name}' has shape "
                    f"{tuple(value.shape)} in the checkpoint but shape "
                    f"{tuple(target.shape)} in this model."
                )

        # The backbone is loaded as-is. The current classifier parameters are
        # included so the load is strict; matching rows are overwritten below.
        state_to_load = dict(pretrained_backbone)
        state_to_load.update(model_classifier)
        model.load_state_dict(state_to_load, strict=True)

        # ------------------------------------------------------------
        # Remap hierarchical classifier rows by taxonomic lineage
        # ------------------------------------------------------------
        old_tree = _classification_tree_from_checkpoint(checkpoint)
        if old_tree is None:
            console.print(
                "[yellow]Warning: the pretrained checkpoint does not contain "
                "classification tree metadata. Only the compatible backbone "
                "parameters were transferred; the new classifier keeps its "
                "fresh initialisation.[/yellow]"
            )
            return

        old_weight = pretrained_classifier.get("classifier.weight")
        new_weight = model_classifier.get("classifier.weight")
        if old_weight is None or new_weight is None:
            raise ValueError(
                "Pretrained checkpoint is incompatible with this model: "
                "the classifier weight parameter is missing."
            )

        n_old = old_weight.shape[0]
        n_new = new_weight.shape[0]

        old_lineages = _classifier_lineages(old_tree)
        new_lineages = _classifier_lineages(model.classification_tree)

        expected_old = set(range(n_old))
        if set(old_lineages) != expected_old:
            raise ValueError(
                "The classification tree in the pretrained checkpoint does not "
                "account for every classifier output row. "
                f"Classifier rows: {n_old}. "
                f"Rows described by the tree: {sorted(old_lineages)}."
            )

        expected_new = set(range(n_new))
        if set(new_lineages) != expected_new:
            raise ValueError(
                "The new classification tree does not account for every "
                "classifier output row. "
                f"Classifier rows: {n_new}. "
                f"Rows described by the tree: {sorted(new_lineages)}."
            )

        old_lineage_to_index = {
            lineage: index for index, lineage in old_lineages.items()
        }
        new_lineage_to_index = {
            lineage: index for index, lineage in new_lineages.items()
        }
        shared_lineages = sorted(set(old_lineage_to_index) & set(new_lineage_to_index))

        if shared_lineages:
            old_indices = torch.tensor(
                [old_lineage_to_index[lineage] for lineage in shared_lineages],
                dtype=torch.long,
            )
            new_indices = torch.tensor(
                [new_lineage_to_index[lineage] for lineage in shared_lineages],
                dtype=torch.long,
            )

            parameters = dict(model.named_parameters())
            with torch.no_grad():
                for name, source in pretrained_classifier.items():
                    target = parameters[name]
                    source_rows = source.index_select(0, old_indices)
                    target.index_copy_(
                        0,
                        new_indices.to(target.device),
                        source_rows.to(device=target.device, dtype=target.dtype),
                    )

        # ------------------------------------------------------------
        # Report transfer statistics
        # ------------------------------------------------------------
        n_shared = len(shared_lineages)
        n_new_only = n_new - n_shared
        n_old_only = n_old - n_shared
        new_percentage = 100.0 * n_shared / n_new if n_new else 0.0
        old_percentage = 100.0 * n_shared / n_old if n_old else 0.0

        console.print(
            f"[green]Transferred {n_shared}/{n_new} classifier rows "
            f"({new_percentage:.1f}% of the new classifier).[/green]"
        )
        console.print(f"Old classifier rows: {n_old}")
        console.print(f"New classifier rows: {n_new}")
        console.print(
            f"Old classifier rows retained: {n_shared} ({old_percentage:.1f}%)"
        )
        console.print(
            f"New classifier rows retaining fresh initialization: {n_new_only}"
        )
        console.print(f"Old classifier rows not transferred: {n_old_only}")
