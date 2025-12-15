# Fruit Freshness Detection

A PyTorch-based ResNet-18 classifier for detecting fruit freshness (fresh/rotten per fruit type) with an optional Gradio web UI.

## Repository Layout

- `fruit.ipynb`: End-to-end notebook to train, evaluate, export the model, and run a Gradio demo UI.
- `outputs/`
  - `resnet18_fruitfresh_best.pt`: Saved best model weights after training.
  - `classes.txt`: Class names saved in the order the model was trained on.
- `dataset/`
  - `train/` and `test/` folders with subfolders per class, e.g.:
    - `freshapples/`, `freshbanana/`, `freshoranges/`
    - `rottenapples/`, `rottenbanana/`, `rottenoranges/`

The notebook expects this folder layout. You can replace the dataset with your own as long as you follow the same structure.

## Setup

1) Create and activate a virtual environment (recommended)

Windows (PowerShell):

```
python -m venv .venv
.\.venv\Scripts\Activate
```

macOS/Linux (bash):

```
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies

```
pip install -r requirements.txt
```

Notes
- If you have a CUDA-enabled GPU and want GPU acceleration, install the matching `torch/torchvision` builds for your CUDA version from PyTorch instructions.
- On Windows the notebook sets `NUM_WORKERS = 0` to avoid DataLoader issues.

## Running the Notebook

1) Open `fruit.ipynb` in Jupyter/VS Code.
2) Ensure your dataset is placed in `dataset/` with the structure described above.
3) Run the notebook cells in order:
   - Build datasets and loaders
   - Train/validate the model (defaults to ResNet-18 with a new head)
   - Evaluate (val/test metrics, confusion matrix, AUC)
   - Save artifacts to `outputs/`
   - (Optional) Run the Gradio UI cell to serve a simple web interface

Artifacts
- After training, weights and class names are saved to `outputs/` and used by the UI cell.

## Gradio Web UI

At the bottom of `fruit.ipynb`, run the cell titled “Web Interface (Gradio)”. It will:
- Load `outputs/resnet18_fruitfresh_best.pt` and `outputs/classes.txt`
- Start a local server (default: `http://127.0.0.1:7860`)
- Provide a drag-and-drop image interface

If you need a public link, set `share=True` inside the `launch()` call in that cell.

## Reproducibility / Troubleshooting

- Set `USE_PRETRAINED=False` in the notebook if your environment blocks downloading pretrained weights.
- If you see DataLoader issues on Windows, keep `NUM_WORKERS=0` and `PIN_MEMORY=False` (the notebook defaults to these).
- CUDA: verify `torch.cuda.is_available()` is `True` before enabling GPU.

## How to Use Your Own Data

1) Prepare your dataset with the same folder layout (class-per-folder) inside `dataset/train` and `dataset/test`.
2) Adjust class labels automatically via `torchvision.datasets.ImageFolder`.
3) Re-run the notebook cells to train and export a new model.

## License

This project is provided as-is for educational/demo purposes.


