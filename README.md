# OAR-SemCom

Reference implementation of **Object-Attribute-Relation Model Driven Adaptive Hierarchical Transmission for Multimodal Semantic Communication**.

The framework transmits a structured **Object-Attribute-Relation (O-A-R) graph** instead of pixels. A cross-modal transmitter fuses image, text, and audio into a compact semantic representation, decouples it into an object base layer and relation/attribute enhancement layers, and schedules the layers by semantic priority under a bandwidth-adaptive policy. A cascaded receiver reconstructs the O-A-R graph directly for downstream machine tasks, so quality degrades gracefully as the channel varies.

## Repository structure

```
OAR-SemCom/
├── scripts/
│   ├── train.py            # training entry point (cv / comm modes)
│   └── eval.py             # evaluation of the main model
├── model/
│   ├── encoders/           # image / text / audio encoders
│   ├── fusion/             # cross-modal semantic fusion
│   ├── semantic/           # routing filters, compressor, AdaptiveJSCC, decoder
│   ├── heads/              # object / relation / attribute heads
│   ├── channel/            # AWGN / fading channel
│   ├── lora/               # LoRA layers and context
│   └── main_model.py       # MultimodalSemanticComm
├── data/
│   └── vg_mm.py            # multimodal Visual Genome dataset and collate_fn
├── utils/                  # losses, metrics, distributed helpers, config, viz
├── configs/                # training configurations (see below)
└── dataset/                # annotations shipped with this repo (see Data)
    ├── vg/                 # vocab + O-A-R label / feature caches (val, test)
    └── annotations/        # multimodal O-A-R annotations (jsonl)
```

## Installation

```bash
conda create -n oarsc python=3.9 -y
conda activate oarsc
# Install a torch build matching your CUDA version first (see https://pytorch.org),
# then the remaining dependencies:
pip install -r requirements.txt
```

## Data

This repository ships the **multimodal O-A-R annotations** that augment Visual Genome (VG) with generated captions and audio labels, together with the label/feature caches for the validation and test splits.

**Included** (`dataset/`):

- `dataset/vg/vocab_mm.json` — object / attribute / relation vocabulary.
- `dataset/vg/{val,test}.h5` — O-A-R graph label caches.
- `dataset/vg/{val,test}_text.h5`, `dataset/vg/{val,test}_audio.h5` — text / audio feature caches.
- `dataset/annotations/vg_multimodal_{train,val}.jsonl` — unified multimodal index (image path, audio basename, caption, relations) consumed by the data loader.
- `dataset/annotations/components/` — per-modality annotations for the train / val / test splits: `vg_labels_*` (objects, attributes, relations), `vg_text_*` (captions), `vg_audio_*` (audio labels).

**Obtain separately** (not tracked here due to size or licensing):

- **VG images** — download from [Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/) and point `--vg_image_dir` at the image root. `image_path` fields are relative (e.g. `VG_100K/1.jpg`).
- **Audio clips** — the generated audio is not distributed; `audio_path` fields store a basename resolved against `--audio_dir`.
- **Train-split label / feature caches** — `train.h5`, `train_text.h5`, `train_audio.h5` exceed the per-file hosting limit and are available on request.

By default the scripts read data from `./dataset/vg/` and `./dataset/annotations/`; run the commands below from the repository root, or override the paths with the corresponding arguments.

## Training

Training proceeds in three stages. Adjust `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` to your hardware; single-GPU runs drop the `torch.distributed.run` wrapper.

**Stage 1 — object backbone (CV mode).**

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --nproc_per_node=2 \
    scripts/train.py --distributed --find_unused_parameters \
    --mode cv --training_stage object_only \
    --lr 4e-4 --batch_size 32 --num_epochs 20
```

**Stage 2 — LoRA fine-tuning of the full O-A-R heads (CV mode).**

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --nproc_per_node=2 \
    scripts/train.py --distributed --find_unused_parameters \
    --mode cv --lr 2e-4 --batch_size 16 \
    --use_lora --lora_rank 8 --lora_alpha 16 \
    --lora_training_stage finetune \
    --lora_task_sampling weighted --lora_task_weights 0.3 0.3 0.4 \
    --obj_head_lr_scale 0.1 --num_epochs 50 \
    --resume <path/to/stage1_checkpoint.pt>
```

**Stage 3 — hierarchical semantic communication (comm mode).** Loads a CV checkpoint and trains the AdaptiveJSCC channel module. Use `--bandwidth_mode random` for robustness across bandwidth regimes.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --nproc_per_node=2 \
    scripts/train.py --distributed --find_unused_parameters \
    --mode comm --snr_db 20 --bandwidth_mode random --bandwidth_weights 0.2 0.3 0.5 \
    --lr 2e-4 --batch_size 16 \
    --use_lora --lora_rank 8 --lora_alpha 16 --lora_training_stage finetune \
    --num_epochs 30 \
    --resume <path/to/stage2_checkpoint.pt>
```

Bandwidth modes: `low` transmits the object base layer only (~33% bandwidth), `mid` adds the relation layer (~67%), `high` transmits all three layers (100%), and `random` samples a mode per batch.

> Use `python -m torch.distributed.run` rather than `torchrun` if `torchrun` binds an unexpected Python interpreter in your environment.

## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval.py \
    --mode comm --snr_db 10 --bandwidth_mode high \
    --resume <path/to/checkpoint.pt>
```

`eval.py` reports Semantic Recall@K and Graph Edit Distance on the recovered O-A-R graph. Vary `--snr_db` and `--bandwidth_mode` to profile the rate-semantic behavior.

## Configurations

`configs/` holds the settings used in our experiments, loadable with `--config`:

- `cv_backbone.yaml`, `cv_lora.yaml`, `cv_joint.yaml` — the CV-mode stages.
- `comm.yaml` — hierarchical communication training.
- `transformer.yaml` — transformer fusion variant.
- `*_8gpu.yaml` — multi-GPU counterparts.

## Citation

If you find this work useful, please cite the paper:

```bibtex
% TODO: add the final citation once the paper is published.
```

## License

Code is released under the [MIT License](LICENSE). The multimodal annotations are derived from Visual Genome; please also observe the [Visual Genome terms of use](https://homes.cs.washington.edu/~ranjay/visualgenome/) when using the data.
