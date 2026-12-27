# CervixMT-MoE

## Introduction

Automated cervical cell classification is critical for scalable cancer screening. Existing deep learning approaches treat each cell image in isolation. They overlook the clinical correlation between cell position within the epithelium and lesion severity. To bridge this gap, we propose CervixMT-MoE, a multi-task classification framework built on a Position-Aware Mixture-of-Experts (PA-MoE) mechanism. The architecture contains three synergistic components. First, a Dual-Path Position Module modulates backbone features using learnable scale-shift parameters. It simultaneously encodes layer semantics via continuous embeddings. Second, a PA-MoE module employs content-driven soft routing for expert specialization to capture diverse cellular morphologies. Third, a multi-source feature fusion head unifies expert-enhanced and semantic representations for joint lesion grading and layer prediction. Extensive experiments on the HMUCervix dataset and the public SIPaKMeD benchmark demonstrate state-of-the-art performance. CervixMT-MoE achieves 80.56% accuracy and an AUC of 0.9674 on HMUCervix. This improves over the Swin Transformer baseline by 7.34% in accuracy. These results confirm that explicitly encoding epithelial spatial hierarchy into expert-based classification substantially enhances discriminative power and diagnostic reliability for cervical cytology.

## Preparing your data

Organize the dataset as follows:

```text
HMUCervix/
├── train/
│   ├── 0_NIML/
│   │   ├── 0_Superficial/
│   │   ├── 1_Intermediate/
│   │   └── 2_Parabasal/
│   ├── 1_ASC-US/
│   ├── 2_LSIL/
│   ├── 4_ASC-H/
│   └── 5_HSIL/
├── val/
│   └── ...
└── test/
    └── ...
```

Place each image in its corresponding five-class and three-class folder. The loader also accepts `0_NILM` as the NILM folder name. The `val` and `test` directories should be separate. Use the validation set for model selection and the test set for final evaluation.

Download or provide the pretrained Swin Transformer checkpoint `swin_base_patch4_window7_224_22kto1k.pth` and note its local path. The dataset and pretrained weights are not included in this repository.

## Running the code

Install the required packages:

```bash
pip install -r requirements.txt
```

### Training

Set the dataset and pretrained-weight paths, then run:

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
  --workers 16 \
  --pin-mem \
  --amp \
  --model-ema \
  --torchcompile
```

Alternatively, edit the paths in `scripts/train_hmucervix.sh` and run:

```bash
bash scripts/train_hmucervix.sh
```

### Testing

Evaluate the best checkpoint on the held-out test set:

```bash
python test.py \
  --data-root "/path/to/HMUCervix" \
  --test-split "test" \
  --checkpoint "./cell_classification_output/cervical_moe_v1/best_model.pth" \
  --num-experts 3 \
  --batch-size 64 \
  --device "cuda:0" \
  --output "./test_results"
```

The evaluation results are saved in the specified output directory.
