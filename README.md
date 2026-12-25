# CASCADE

CASCADE (Cross-modal Adaptive Semantic Context-Aware Dynamic Ensemble) is a fusion module on MVLT for scene text recognition. It decouples a per-image linear fusion coefficient \(\alpha\) from a per-image residual scaling coefficient \(\delta\), both conditioned on a learned scalar \(\beta\) read from the visual CLS token, and exposes these three scalars for measurement.

## Dependencies

- PyTorch 1.12.0
- timm 0.3.2
- lmdb, pillow, torchvision, tensorboard

## Data

Training uses MJSynth and SynthText. Evaluation uses IIIT5K, SVT, IC13, IC15, SVTP, and CUTE80. The expected layout is:

```text
data/
  training/
    MJ/
    ST/
  evaluation/
    IIIT5k_3000/
    SVT/
    IC13_857/
    IC15_1811/
    SVTP/
    CUTE80/
```

## Training and testing

Place the MVLT initialization at `models/MVLT_star_pretrained.pth`, then run:

```bash
bash scripts/run_mvlt_cascade_train.sh models/MVLT_star_pretrained.pth output/cascade_full
bash scripts/run_mvlt_cascade_test.sh output/cascade_full/checkpoint-best.pth
```

The training script uses 20,000 iterations, batch size 32 per GPU, seed 0, and a CASCADE learning-rate multiplier of 10. Checkpoint selection and the six-benchmark test use the same label filtering: length at most 25, lowercased alphanumeric labels. The test script restores CASCADE switches from the checkpoint, so ablation weights are evaluated with the architecture used in training.
