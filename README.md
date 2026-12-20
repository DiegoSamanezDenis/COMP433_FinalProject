# COMP433 Final Project: Learning from Limited Image Data

This project studies binary CIFAR-10 classification under limited training data.

- **Challenge 1:** 100 training images (50 per class), with no external data or pretrained weights.
- **Challenge 2:** the same 100-image limit, but external/pretrained models and allowed external data may be used.

The repository explores from-scratch ViT, CNN, and RNN methods for Challenge 1 and pretrained ViT/CNN methods for Challenge 2. Results and analysis are documented in [report.pdf](report.pdf).

## Team

- Quinton Shannon (40283158)
- Ryo Sato (40279749)
- Diego Samanez Denis (40286385)

## Repository layout

- `notebooks/`: Challenge 1 and Challenge 2 experiments (Colab-oriented).
- `common/`: shared data loading, augmentation, experiment, and evaluation utilities.
- `test_splits/`: 50 fixed final evaluation instances and loading helpers.
- `tests/`: unit tests for shared utilities.
- `final_eval.ipynb`: additional final-evaluation notebook.
- `figures/`: experiment plots used in the report.

## Setup

The notebooks are designed for Google Colab with a GPU. Clone the repository, open a notebook under `notebooks/`, mount Google Drive if saving results there, and run the setup cells. The notebooks may require these packages:

```text
torch torchvision torchaudio numpy pandas scipy scikit-learn matplotlib timm
```

For a local Jupyter environment, from the repository root:

```bash
python -m pip install torch torchvision numpy pandas scipy scikit-learn matplotlib timm jupyter
jupyter notebook
```

Notebook setup cells contain Colab/Drive-specific paths and should be adjusted for a local checkout. CIFAR-10 is downloaded automatically by torchvision when needed.

## Running experiments

1. Open the relevant notebook:
   - Challenge 1: `notebooks/c1_vit.ipynb`, `c1_cnn.ipynb`, or `c1_rnn.ipynb`.
   - Challenge 2: `notebooks/c2_vit.ipynb` or `c2_cnn.ipynb`.
2. Ensure the repository root is available on `PYTHONPATH` (the notebooks' setup cells normally add `/content/dl-project`).
3. Run the notebook cells to reproduce development experiments and write CSV results/plots.
4. Use `final_eval.ipynb` or the notebook's official-evaluation cells for the supplied fixed splits.

For official final evaluation, reinitialize/restart each model for every instance and do not use final test accuracy to tune hyperparameters. For Challenge 2, start each instance from the same allowed pretrained checkpoint. Do not carry fine-tuned parameters across instances.

## Tests

Run the shared utility tests from the repository root:

```bash
python -m unittest discover -s tests
```

## Constraints

Challenge 1 methods must not use external data or pretrained weights. Challenge 2 permits allowed external data/pretrained models, but training/fine-tuning must use only the supplied 100 in-task CIFAR-10 images and must not use additional CIFAR-10 training images or models trained on them.
