# CNN_Cls_miniNAS

A mini Neural Architecture Search (NAS) framework for CNN-based image classification, built from scratch as part of the SID Multidisciplinary Project (Workshop 02) at ESI Algiers.

## Project Structure

```
CNN_CLS_MININAS/
├── configs/
│   └── config_test.yaml       # NAS configuration file
├── data/                      # Place dataset files here (not tracked by Git)
├── outputs/                   # Generated at runtime
├── nas_framework/
│   ├── __init__.py
│   ├── io_module.py           # Config loading, data loading, saving results
│   ├── model_builder.py       # Builds PyTorch models from architecture dicts
│   ├── search_space/
│   │   ├── __init__.py
│   │   └── layers_based.py    # SearchSpace ABC + LayersBased implementation
│   ├── search_strategy/
│   │   ├── __init__.py
│   │   └── random_search.py   # SearchStrategy ABC + RandomSearch implementation
│   └── validation_strategy/
│       ├── __init__.py
│       └── full_training.py   # ValidationStrategy ABC + FullTraining implementation
├── nas.py                     # Entry point
├── requirements.txt
└── README.md
```

## How to Run

```bash
python nas.py ./configs/config_test.yaml
```

## Configuration

The config file (`configs/config_test.yaml`) defines three components:

- **SearchSpace**: layer types, counts, channels, kernel sizes, etc.
- **SearchStrategy**: search method and number of iterations
- **ValidationStrategy**: optimizer, epochs, metrics, and data paths

## Output

After running, the `outputs/` folder will contain:

- `accuracies.txt` — summary of all models with the winner highlighted
- `model_XX_loss.png` — loss curve per model
- `model_XX_stats.json` — architecture and metrics per model
- `model_XX_arch.py` — auto-generated code for the winning architecture
- `model_XX_full_model.pth` — saved weights of the best model

## Requirements

```bash
pip install -r requirements.txt
```

## Dataset

The MNIST dataset (CSV format) is **not included** in this repository due to file size constraints.

Download it from Kaggle: https://www.kaggle.com/datasets/oddrationale/mnist-in-csv

Once downloaded, place the files as follows:

```
data/
├── mnist_train.csv
└── mnist_test.csv
```

## Authors

Developed at **ESI Algiers** as part of the SID Multidisciplinary Project — Workshop 02.
