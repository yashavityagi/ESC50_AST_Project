# Environmental Sound Classification with AST on ESC-50

This project performs Environmental Sound Classification (ESC) on the ESC-50 dataset using a pretrained Audio Spectrogram Transformer (AST). The implementation follows a linear probing strategy: the pretrained AST encoder is frozen, and only a new 50-class classifier head is trained for ESC-50.

## Project Summary

- Dataset: ESC-50, 2,000 five-second environmental audio clips
- Classes: 50 balanced classes, 40 clips per class
- Model: `MIT/ast-finetuned-audioset-10-10-0.4593`
- Split: folds 1-4 for training, fold 5 for testing
- Training method: frozen AST encoder + trainable linear classifier
- Final test accuracy: 93.25% on fold 5

## Repository Structure

```text
.
├── notebooks/
│   └── ESC50_AST_Linear_Probe.ipynb
├── src/
│   └── esc50_ast_linear_probe.py
├── checkpoints/
│   └── ast_esc50_linear_probe/
│       ├── classifier_head.pt
│       ├── label_maps.json
│       ├── preprocessor_config.json
│       ├── run_metadata.json
│       └── training_history.csv
├── output/
│   └── pdf/
│       └── ESC50_AST_Project_Report.pdf
├── requirements.txt
└── README.md
```

The ESC-50 dataset itself is not committed because it is large. Place `ESC-50-master.zip` or the extracted `ESC-50-master/` folder in the project root before running the notebook.

## Setup

Create and activate a Python environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

Open:

```text
notebooks/ESC50_AST_Linear_Probe.ipynb
```

## How to Run

In the notebook, use:

```python
RUN_MODE = "quick"
```

for a small sanity check. Use:

```python
RUN_MODE = "full"
```

for the final experiment.

The full experiment trains on folds 1-4 and evaluates on fold 5.

## Results

The full run produced:

| Metric | Value |
|---|---:|
| Final test accuracy | 93.25% |
| Test clips | 400 |
| Correct predictions | 373 |
| Trainable parameters | 39,986 |
| Total parameters | 86,227,250 |
| Trainable percentage | 0.0464% |

## Saved Checkpoint

The trained linear classifier head is saved at:

```text
checkpoints/ast_esc50_linear_probe/classifier_head.pt
```

The frozen AST encoder is reloaded from Hugging Face using:

```text
MIT/ast-finetuned-audioset-10-10-0.4593
```

Because only the classifier head is trained, the checkpoint is lightweight and included in this repository.

## Report

The project report PDF is available at:

```text
output/pdf/ESC50_AST_Project_Report.pdf
```

## Notes

This project was run on an Apple Silicon Mac using PyTorch MPS acceleration. If MPS is unavailable, the notebook falls back to CUDA if available, otherwise CPU.
