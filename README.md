# VioPeru — Independent PyTorch Reimplementation (SME + STE + GTE)

An independent, faithful PyTorch reimplementation of the violence-recognition model from:

> H. A. Huillcen Baca, F. de L. Palomino Valdivia, J. C. Gutierrez Caceres,
> "Efficient Human Violence Recognition for Surveillance in Real Time,"
> *Sensors* 2024, 24(2), 668. https://doi.org/10.3390/s24020668

The authors released the **VioPeru dataset** but not the model code, so this repository
rebuilds the three-module architecture — Spatial Motion Extractor (SME), Short Temporal
Extractor (STE), Global Temporal Extractor (GTE) — from the paper text.

> **Disclaimer.** This is an independent reimplementation, not affiliated with the original
> authors. All numbers reported here are our own reproduction attempts, **not** the authors'
> reported results.

## What reproduces
- **Architecture budget** matches the paper: ~3.5 M parameters / ~3.13 GFLOPs, a single shared
  MobileNetV2 backbone applied across the temporal window (verify with `scripts/arch_gate.py`).
- **Hockey Fight** benchmark: ~0.985 accuracy (the paper reports 0.982).

## Open questions / documented divergences from the paper
Some details are unspecified in the text, or — implemented literally — did not train in our
build. Where this repository makes a choice, it is listed here (these are exactly the points
we would value the authors' clarification on):

| # | Paper text | This implementation | Status |
|---|---|---|---|
| Optimizer / LR | Adam, lr 1e-3, 100 epochs | lr 1e-3 collapses to a constant output in our build; we use **AdamW** with a sub-threshold / OneCycle schedule | open — `--optimizer`, `--scheduler` |
| GTE head | "two FC layers + sigmoid"; widths unspecified | SE-style reduction r=16; the resulting width-1 ReLU is dead at init, so we default to **identity** | open — `--gte-activation`, `--gte-hidden` |
| SME mask (Eq. 1) | grayscale motion difference; binarization not stated | hard threshold `d > 0.10` to mask the frame | open — `--distance-mode`, threshold in `model/sme.py` |
| Eq. 2 aggregation | sum over RGB channels | channel **mean** | open |

## Layout
- `model/` — the architecture (SME, STE, GTE, model assembly, backbone-freeze policy, BN utils).
- `scripts/` — training, evaluation, SME pre-caching, architecture / efficiency gates, CV split.

## Datasets
**Not included.** Obtain the VioPeru dataset from the original authors, and the public benchmarks
(RWF-2000, Hockey Fight, Movies) from their respective sources. All dataset locations are passed
as command-line arguments; nothing is hardcoded.

## Quick start
```bash
pip install -r requirements.txt
python scripts/arch_gate.py        --help   # verify param/FLOP budget
python scripts/cache_sme.py        --help   # 1) pre-compute SME pseudo-images
python scripts/train_eval.py       --help   # 2) train
python scripts/eval_checkpoint.py  --help   # 3) evaluate a checkpoint
```

## License
MIT (see `LICENSE`). The paper and the VioPeru dataset remain the property of their original authors.
