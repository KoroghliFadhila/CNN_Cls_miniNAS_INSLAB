import yaml
import os
import json
import torch
import matplotlib.pyplot as plt


def load_config(path: str) -> dict:
    """Load and parse a YAML config file."""
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config


def store_model_keeper(path: str, model_and_stats: dict):
    """
    Store metrics, loss history plot, and generated architecture code.
    model_and_stats keys:
        - architecture: dict (WS01 format)
        - metrics: dict (acc_val, runtime, ...)
        - loss_history: list of floats
        - model_id: str
        - generated_code: str (optional)
    """
    os.makedirs(path, exist_ok=True)
    model_id = model_and_stats.get("model_id", "model")

    # Save metrics + architecture
    metrics      = model_and_stats.get("metrics", {})
    architecture = model_and_stats.get("architecture", {})
    record = {"model_id": model_id, "architecture": architecture, "metrics": metrics}
    with open(os.path.join(path, f"{model_id}_stats.json"), "w") as f:
        json.dump(record, f, indent=2, default=str)

    # Save loss history plot
    loss_history = model_and_stats.get("loss_history", [])
    if loss_history:
        plt.figure()
        plt.plot(loss_history, label="Training Loss")
        plt.xlabel("Epoch"); plt.ylabel("Loss")
        plt.title(f"Loss History — {model_id}")
        plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(path, f"{model_id}_loss.png"))
        plt.close()

    # Save generated architecture code
    generated_code = model_and_stats.get("generated_code", "")
    if generated_code:
        with open(os.path.join(path, f"{model_id}_arch.py"), "w") as f:
            f.write(generated_code)

    print(f"[IO] Stored keeper for '{model_id}' to '{path}'")


def load_data(url: str, batch_size: int):
    """Load MNIST from CSV file and return a DataLoader."""
    import pandas as pd
    from torch.utils.data import TensorDataset, DataLoader

    df     = pd.read_csv(url)
    labels = torch.tensor(df.iloc[:, 0].values, dtype=torch.long)
    pixels = torch.tensor(df.iloc[:, 1:].values, dtype=torch.float32) / 255.0
    images = pixels.view(-1, 1, 28, 28)
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=True)


def save_accuracies(path: str, results: list):
    """Save all model accuracies to a .txt file and identify the winner."""
    lines = []
    best  = max(results, key=lambda r: r["metrics"].get("acc_val", 0))
    for r in results:
        lines.append(
            f"Model: {r['model_id']} | acc_val: {r['metrics'].get('acc_val', 'N/A'):.4f}"
            f" | runtime: {r['metrics'].get('runtime', 0.0):.2f}s"
        )
    lines.append(f"\nWINNER: {best['model_id']} with acc_val={best['metrics'].get('acc_val', 0):.4f}")
    content = "\n".join(lines)
    with open(os.path.join(path, "accuracies.txt"), "w") as f:
        f.write(content)
    print("[IO] Accuracies saved.")
    print(content)
    return best
