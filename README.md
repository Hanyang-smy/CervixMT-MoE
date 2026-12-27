# CervixMT-MoE

A reproducible, modular implementation of the Swin Transformer + Position-Aware Mixture-of-Experts framework for cervical cytology classification. The project includes dataset loading, training, validation, held-out testing, single-image/folder inference, and Chinese usage instructions.

> **Important scope note.** This repository is a cleaned and modularized implementation based on the training script supplied by the author. It is not possible to verify numerical reproduction without the original HMUCervix files, the exact Swin checkpoint, and the original runtime environment. Do not claim that the included code has independently reproduced the paper's reported scores until it has been run on the same data split and checkpoint.

## 1. Method preserved

- Backbone: `swin_base_patch4_window7_224` from `timm`.
- Five-class output: NILM, ASC-US, LSIL, ASC-H, HSIL.
- Auxiliary three-class position prediction: Superficial, Intermediate, Parabasal.
- GateNet receives the global visual feature only and produces soft expert weights.
- Each expert receives the visual feature and a three-class one-hot position signal. The position signal modulates expert features through the learned scale/shift branches.
- The MoE output is residual-fused with the visual feature. The position embedding is concatenated with the enhanced visual feature before the final five-class classifier.
- Paper/reference configuration: **3 experts**.

## 2. Repository layout

```text
CervixMT-MoE/
├── configs/hmucervix.yaml
├── datasets/
│   ├── cervix_dataset.py
│   └── transforms.py
├── engine/
│   ├── evaluator.py
│   └── trainer.py
├── models/model.py
├── scripts/
│   ├── train_hmucervix.sh
│   └── test_hmucervix.sh
├── utils/
│   ├── metrics.py
│   └── misc.py
├── train.py
├── test.py
├── predict.py
├── requirements.txt
└── README.md
```

## 3. Environment

Recommended starting point:

- Python 3.10 or 3.11
- PyTorch 2.1+ and a matching torchvision build
- CUDA-compatible PyTorch for GPU training

```bash
conda create -n cervixmoe python=3.10 -y
conda activate cervixmoe
# Install the CUDA build of torch/torchvision appropriate for your machine first.
pip install -r requirements.txt
```

If you do not want to install Lion, run with `--opt adamw`. The code intentionally raises a clear error rather than silently changing the optimizer when `--opt lion` is selected but `lion-pytorch` is unavailable.

## 4. Dataset format

Set `--data-root` to a directory containing split folders. Each split must follow the nested class layout below:

```text
HMUCervix/
├── train/
│   ├── 0_NIML/                 # NILM; 0_NILM is also accepted
│   │   ├── 0_Superficial/
│   │   ├── 1_Intermediate/
│   │   └── 2_Parabasal/
│   ├── 1_ASC-US/
│   ├── 2_LSIL/
│   ├── 4_ASC-H/
│   └── 5_HSIL/
├── val/
│   └── ... same structure ...
└── test/
    └── ... same structure ...
```

The dataset loader maps the five diagnostic classes to IDs 0–4 and the three epithelial-position classes to IDs 0–2. The loader currently accepts the folder spellings present in the original script (`0_NIML`, `1_ASC-US`, `2_LSIL`, `4_ASC-H`, `5_HSIL`) and also accepts `0_NILM` and `3_ASC-H` for common naming variants. Verify the actual folder names before training. Unsupported folder names are reported/ignored; do not silently rename clinical labels without checking the dataset annotation protocol.

**Split integrity:** `val` is used for model selection and early stopping. `test` is evaluated only after training and must not be used for model selection. In the author's HMUCervix setup, the 1,878-image held-out split is the test set, not validation. If that is the split available to you, do not point `--val-split` at it; provide a genuinely separate validation split or define a validation protocol before training.

## 5. Pretrained Swin weights

The original training script loads a local checkpoint named `swin_base_patch4_window7_224_22kto1k.pth`. Supply its path explicitly:

```bash
--pretrained-path /absolute/path/to/swin_base_patch4_window7_224_22kto1k.pth
```

The loader accepts a checkpoint whose parameter dictionary is stored under `model`, `state_dict`, or directly at the root. It prints the number of missing/unexpected keys. Review those counts: `strict=False` is used only for backbone initialization, not for final model checkpoint loading.

If no pretrained path is supplied, the Swin backbone is randomly initialized. That is a different experiment and should not be presented as the paper's pretrained setup.

## 6. Train

The reference command below explicitly sets three experts (this is important: the historical script's parser default was one expert, while the reported PA-MoE configuration uses three):

```bash
python train.py \
  --data-root "/path/to/HMUCervix" \
  --pretrained-path "/path/to/swin_base_patch4_window7_224_22kto1k.pth" \
  --device "cuda:0" \
  --num-experts 3 \
  --batch-size 64 \
  --epochs 300 \
  --lr 5e-5 \
  --opt lion \
  --sched cosine \
  --warmup-epochs 5 \
  --patience 50 \
  --mixup 0.5 \
  --cutmix 0.5 \
  --color-jitter 0.4 \
  --smoothing 0.1 \
  --drop-path 0.1 \
  --output "./cell_classification_output" \
  --experiment "cervical_moe_v1" \
  --log-interval 50 \
  --workers 16 \
  --pin-mem \
  --amp \
  --model-ema
```

Or edit paths in `scripts/train_hmucervix.sh` and execute it. You can also use the included YAML config: `python train.py --config configs/hmucervix.yaml`; explicit command-line arguments override YAML values.

### Loss and training behavior

The implementation retains the loss structure and coefficients in the supplied training script:

- Main five-class classification loss and auxiliary three-class position loss, weighted by 0.9 and 0.1.
- Expert load-balance penalty: coefficient 0.3.
- Routing entropy term: coefficient 0.05, subtracted from the total loss.
- Gradient clipping at 1.0.
- Optional AMP and EMA.

The supplied implementation applies MixUp/CutMix to images and five-class labels while retaining the original three-class labels for the position-conditioned experts and auxiliary position loss. This reproduces the original training policy, but it is a methodological choice worth documenting: after image mixing, the position target is not itself mixed. Do not change this silently when comparing with historical results.

During training, the ground-truth three-class position label conditions the experts; during validation/test/inference, the predicted position class is used. This is a teacher-forcing-style train/evaluation difference inherited from the original forward call pattern and should be disclosed in the paper/repository documentation.

### Flags from the historical shell command

- `--num-experts 3` is explicitly included here; do not rely on the old default of 1.
- `--torchcompile` is supported on PyTorch 2.x. It is omitted from the default example for stability; add it only after confirming the environment supports it.
- `--aa` and `--train-interpolation` are accepted as compatibility arguments but are not used by the transform pipeline, matching the fact that the original script declared them without applying them.
- `--checkpoint-hist` is accepted for command compatibility; this cleaned version keeps `best_model.pth` and `last_checkpoint.pth` rather than a rotating history of epoch checkpoints.

## 7. Test (held-out test split)

Run this only after selecting the checkpoint using validation data:

```bash
python test.py \
  --data-root "/path/to/HMUCervix" \
  --test-split "test" \
  --checkpoint "./cell_classification_output/cervical_moe_v1/best_model.pth" \
  --pretrained-path "/path/to/swin_base_patch4_window7_224_22kto1k.pth" \
  --num-experts 3 \
  --batch-size 64 \
  --device "cuda:0" \
  --output "./test_results"
```

The test script reports five-class and three-class Accuracy, macro Precision/Recall/F1, weighted F1, macro one-vs-rest AUC, per-class sensitivity/specificity, confusion matrices, and classification reports. AUC is computed from softmax probabilities, not hard class predictions. Outputs include JSON metrics, NPZ probabilities/labels, and CSV confusion matrices.

## 8. Inference

Single image:

```bash
python predict.py --input /path/to/cell.png \
  --checkpoint ./cell_classification_output/cervical_moe_v1/best_model.pth \
  --pretrained-path /path/to/swin_base_patch4_window7_224_22kto1k.pth
```

Folder:

```bash
python predict.py --input /path/to/images/ \
  --checkpoint ./cell_classification_output/cervical_moe_v1/best_model.pth \
  --pretrained-path /path/to/swin_base_patch4_window7_224_22kto1k.pth \
  --output predictions.json
```

## 9. Outputs

Training outputs are saved under `<output>/<experiment>/`:

- `best_model.pth`: best validation-accuracy checkpoint; stores the EMA weights when EMA is enabled.
- `last_checkpoint.pth`: latest checkpoint.
- `history.json`: epoch-level training/validation history.

The test output directory contains `test_metrics.json`, `test_predictions.npz`, and two confusion-matrix CSV files.

## 10. Reproducibility checklist before public release

1. Confirm the exact dataset folder names and the five-/three-class label mapping.
2. Confirm the local Swin checkpoint provenance and checksum; do not upload restricted pretrained weights without permission.
3. Confirm that train/validation/test splits are patient-independent if patient IDs are available.
4. Confirm the validation split is separate from the 1,878-image held-out test set.
5. Record Python, PyTorch, torchvision, timm, CUDA, GPU, and Lion versions.
6. Run a one-epoch smoke test first, then the full training command.
7. Publish the actual training log/config and the exact evaluation protocol. Do not report a test result obtained during checkpoint selection as an unbiased final test result.

## 11. License and data availability

No license is declared in this starter repository. Before publishing, choose a license that matches the rights of all included code and dependencies. Do not distribute HMUCervix images, patient-related data, or third-party pretrained weights unless their terms explicitly permit redistribution. A public code repository can provide scripts and data-preparation instructions without hosting private data.

### Existing checkpoint compatibility

`test.py` and `predict.py` can load both checkpoints produced by this repository and the original training script's checkpoint dictionary (`state_dict`, or `ema_state_dict` when present). For a historical checkpoint, pass `--num-experts 3` explicitly. The model's backbone initialization checkpoint is not required when loading a complete trained-model checkpoint because the trained checkpoint already contains the backbone parameters; `--pretrained-path` is optional in test/inference.
