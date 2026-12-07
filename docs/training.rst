================================
Training
================================

Once you have :doc:`preprocessed <preprocessing>` the dataset, you can train the model.

Small Model 
================================

Here is an example to train the model with the default parameters which results in the small Barbet model.

.. code-block:: bash

    LAYERS=6
    barbet-tools train  \
        --memmap  preprocessed/esm${LAYERS}.npy \
        --memmap-index  preprocessed/esm${LAYERS}.txt \
        --treedict  preprocessed/esm${LAYERS}.st \
        --max-learning-rate 0.0002 \
        --max-epochs 70 \
        --train-all \
        --embedding-model ESM${LAYERS} \
        --run-name "Barbet-ESM${LAYERS}-small"

This will create a model in the ``logs/Barbet-ESM6-small`` directory. The checkpoint with the weights will be saved in the directory called:
``logs/Barbet-ESM6-small/version_0/checkpoints/``. Use the smaller checkpoint with the ``weights`` prefix. 
The larger checkpoint with the ``checkpoint`` prefix includes optimizer state and you can delete this file once the training is finished.

If you want to use Weights and Biases for logging, you can add the ``--wandb`` option to the command.

Large Model 
================================

If you want to train the large Barbet model, you can use the following command:

.. code-block:: bash

    LAYERS=6
    barbet-tools train  \
        --memmap  preprocessed/esm${LAYERS}.npy \
        --memmap-index  preprocessed/esm${LAYERS}.txt \
        --treedict  preprocessed/esm${LAYERS}.st \
        --features 1536 \
        --max-learning-rate 0.0002 \
        --max-epochs 70 \
        --train-all \
        --embedding-model ESM${LAYERS} \
        --run-name "Barbet-ESM${LAYERS}-large"


Checkpoint-based Training
================================

Local standard models
---------------------

The standard Barbet models and GTDB marker databases can be pre-downloaded:

.. code-block:: bash

    pixi run barbet-tools download-models --models-dir /path/to/models

or, when ``BARBET_MODELS_DIR`` is already set:

.. code-block:: bash

    pixi run barbet-tools download-models

Barbet then uses the files in ``BARBET_MODELS_DIR`` automatically when it selects
a standard checkpoint or a marker database, instead of downloading from figshare
or GTDB. Any file missing from that directory is fetched from the published URL
as usual and cached by TorchApp.

The ESM2 embedding weights are downloaded lazily on first use and cached in
``$TORCH_HOME/hub`` (default ``~/.cache/torch/hub``). Pre-download them with:

.. code-block:: bash

    pixi run barbet-tools download-models --models-dir /path/to/models \
        --esm-layers 6,12 --esm-hub-dir /data/torch-hub/hub

Then export ``TORCH_HOME`` to the parent of ``--esm-hub-dir`` so Barbet reuses
those weights.

Training from a pretrained Barbet model
---------------------------------------

Barbet can initialise a new training run from an existing checkpoint:

.. code-block:: bash

    barbet-tools train \
        --pretrained-checkpoint /path/to/pretrained.ckpt \
        ...

This starts a new training run with:

* Pretrained model parameters.
* A fresh optimizer.
* A fresh learning-rate scheduler.
* Epoch and global-step counters reset.
* The training dataset and classification tree supplied for the new run.

When training on an updated GTDB release, Barbet automatically transfers compatible
backbone parameters and hierarchical classifier rows corresponding to shared taxonomic
lineages. New or changed taxonomic outputs retain their fresh initialization.

Resuming interrupted training
------------------------------

To resume an interrupted training run, use:

.. code-block:: bash

    barbet-tools train \
        --resume-checkpoint /path/to/last.ckpt \
        ...

This restores the complete Lightning training state. The original training
configuration, model architecture, dataset, and taxonomy should remain unchanged.

The two checkpoint options are mutually exclusive.

Checkpoint types
----------------

.. list-table::
   :header-rows: 1

   * - Checkpoint
     - Purpose
   * - ``weights-*.ckpt``
     - Model initialization or inference, provided required metadata is available
   * - ``checkpoint-*.ckpt``
     - Full training state or pretrained initialization
   * - ``last.ckpt``
     - Most recent saved full training state for resumption

Only load checkpoints from trusted sources. Full Lightning checkpoints may contain
serialized Python objects.

Example: fine-tuning on a new GTDB release
------------------------------------------

The following SLURM script fine-tunes an existing ESM6 Barbet model trained on GTDB
r226 using new r232 data.

.. code-block:: bash

    #!/bin/bash

    #SBATCH --job-name=ar53-r232-ft
    #SBATCH --ntasks=1
    #SBATCH --cpus-per-task=4
    #SBATCH --mem-per-cpu=12G
    #SBATCH -t 1-0:00:00
    #SBATCH -p gpu-h100,gpu-a100
    #SBATCH --gres=gpu:1
    #SBATCH --account=punim2199

    set -euo pipefail

    DOMAIN=ar53
    ESM_LAYERS=6

    FEATURES=768
    ATTENTION=512
    STACK_SIZE=32

    GROWTH=2
    LAYERS=2
    LR=0.0001
    EPOCHS=70
    BATCH=4

    PREPROCESSED_DIR="/data/gpfs/projects/punim2199/wytamma/barbet-232-training/preprocessed"

    PRETRAINED_CHECKPOINT="/data/gpfs/projects/punim2199/rob/barbet/outputs/ar53-stack-esm6.td-b4f768l2g2lr0.0002ep70a512s32val0-r226/lightning_logs/version_2/checkpoints/checkpoint-epoch=65-genus=0.78.ckpt"

    DATA_DIR="${PREPROCESSED_DIR}/${DOMAIN}/esm${ESM_LAYERS}"

    TREEDICT="${DATA_DIR}/esm${ESM_LAYERS}.td"

    MEMMAP_INDEX="${DATA_DIR}/esm${ESM_LAYERS}.txt"

    MEMMAP_SOURCE="${DATA_DIR}/esm${ESM_LAYERS}.npy"

    # Use a job-specific temporary directory to avoid conflicts
    # with other training jobs or GTDB releases.
    JOB_TMP_DIR="$(mktemp -d \
        "${SLURM_TMPDIR:-/tmp}/barbet-${SLURM_JOB_ID:-local}.XXXXXX")"

    trap 'rm -rf -- "$JOB_TMP_DIR"' EXIT

    MEMMAP="${JOB_TMP_DIR}/${DOMAIN}-esm${ESM_LAYERS}-r232.npy"

    cp "$MEMMAP_SOURCE" "$MEMMAP"

    RUN_NAME="${DOMAIN}-esm${ESM_LAYERS}-b${BATCH}f${FEATURES}l${LAYERS}g${GROWTH}lr${LR}ep${EPOCHS}a${ATTENTION}s${STACK_SIZE}-r226-to-r232-finetune"

    OUTPUT_DIR="outputs/${RUN_NAME}"

    if [[ ! -f "$PRETRAINED_CHECKPOINT" ]]; then
        echo "Pretrained checkpoint not found:" >&2
        echo "$PRETRAINED_CHECKPOINT" >&2
        exit 1
    fi

    pixi run barbet-tools train \
        --memmap "$MEMMAP" \
        --memmap-index "$MEMMAP_INDEX" \
        --treedict "$TREEDICT" \
        --features "$FEATURES" \
        --intermediate-layers "$LAYERS" \
        --growth-factor "$GROWTH" \
        --max-epochs "$EPOCHS" \
        --attention-size "$ATTENTION" \
        --stack-size "$STACK_SIZE" \
        --batch-size "$BATCH" \
        --max-learning-rate "$LR" \
        --embedding-model "ESM${ESM_LAYERS}" \
        --pretrained-checkpoint "$PRETRAINED_CHECKPOINT" \
        --output-dir "$OUTPUT_DIR" \
        --run-name "$RUN_NAME" \
        --num-workers "$SLURM_CPUS_PER_TASK" \
        --project-name "Barbet-${DOMAIN}" \
        --wandb-entity "mariadelmarq-The University of Melbourne" \
        --wandb

The learning rate of ``0.0001`` is a proposed fine-tuning starting point, not an
empirically established optimum.

Optional automatic resumption
-----------------------------

The SLURM script can automatically resume a previously interrupted fine-tuning run
instead of reinitializing it from the original pretrained model.

Before the training command, add:

.. code-block:: bash

    CHECKPOINT_ARGS=(
        --pretrained-checkpoint
        "$PRETRAINED_CHECKPOINT"
    )

    if [[ -d "$OUTPUT_DIR" ]]; then
        LAST_CHECKPOINT="$(
            find "$OUTPUT_DIR" \
                -type f \
                -name 'last.ckpt' \
                -printf '%T@\t%p\n' |
            sort -nr |
            sed -n '1{s/^[^\t]*\t//;p;}'
        )"

        if [[ -n "$LAST_CHECKPOINT" ]]; then
            echo "Resuming interrupted fine-tuning run:"
            echo "$LAST_CHECKPOINT"

            CHECKPOINT_ARGS=(
                --resume-checkpoint
                "$LAST_CHECKPOINT"
            )
        fi
    fi

Then replace:

.. code-block:: bash

    --pretrained-checkpoint "$PRETRAINED_CHECKPOINT" \

with:

.. code-block:: bash

    "${CHECKPOINT_ARGS[@]}" \

Automatic resumption should only be used when the output directory uniquely
identifies the intended training configuration.

Advanced Training
================================

See more options for training with the command:

.. code-block:: bash

    barbet-tools train --help