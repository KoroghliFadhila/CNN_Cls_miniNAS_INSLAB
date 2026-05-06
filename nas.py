import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import nas_framework.io_module as io_module
import torch
from nas_framework.search_space.layers_based import LayersBased
from nas_framework.search_strategy.random_search import RandomSearch
from nas_framework.validation_strategy.full_training import FullTraining
from nas_framework.model_builder import generate_code


def architecture_search(config: dict, output_path: str = "outputs") -> list:
    # Define search space
    ss_cfg  = config["SearchSpace"].copy()
    ss_cfg.pop("type", None)
    search_space = LayersBased().define_space(ss_cfg)

    # Search strategy
    strat_cfg = config["SearchStrategy"]
    nbr_iter  = strat_cfg.get("nbr_iterations", 5)
    strategy  = RandomSearch()

    # Load data
    val_cfg      = config["ValidationStrategy"]
    trn_data     = val_cfg["trn_data"]
    val_data_cfg = val_cfg["val_data"]
    print("[NAS] Loading training data...")
    train_loader = io_module.load_data(trn_data["url"], trn_data["batch"])
    print("[NAS] Loading validation data...")
    val_loader   = io_module.load_data(val_data_cfg["url"], val_data_cfg["batch"])

    # Validation strategy
    validator = FullTraining(val_cfg, train_loader, val_loader)

    results = []

    for i in range(nbr_iter):
        print(f"\n{'='*55}")
        print(f"[NAS] Iteration {i+1}/{nbr_iter}")

        architecture = strategy.generate_architecture(search_space)
        print(f"[NAS] Architecture: {len(architecture['hidden_layers'])} layers | "
              f"mlp_units={architecture['mlp_units']}")

        result = validator.validate(architecture)

        if result.get("error"):
            print(f"[NAS] Skipped — {result['error']}")
            continue

        results.append({
            "model_id":     f"model_{i+1:02d}",
            "architecture": architecture,
            "metrics":      result["metrics"],
            "loss_history": result["loss_history"],
            "model":        result["model"],           
            "result":       result,
        })

        print(f"[NAS] model_{i+1:02d} → metrics: {result['metrics']}")

    return results


def main(config_path: str, output_path: str = "outputs"):
    print(f"[NAS] Loading config: {config_path}")
    config = io_module.load_config(config_path)
    os.makedirs(output_path, exist_ok=True)

    print("\n[NAS] Starting architecture search...\n")
    results = architecture_search(config, output_path)

    if not results:
        print("[NAS] No valid models found.")
        return

    # Find the best model
    best = max(results, key=lambda r: r["metrics"].get("acc_val", 0))
    best_id = best["model_id"]
    print(f"[NAS] Best model found: {best_id} with acc_val = {best['metrics'].get('acc_val', 0):.4f}")

    # Save the best model 
    best_model_path = os.path.join(output_path, f"{best_id}_full_model.pth")
    torch.save(best["model"], best_model_path)
    print(f"[NAS] Saved best full model  → {best_model_path}")

    # Save accuracies summary
    winner = io_module.save_accuracies(output_path, results)

    # Generate code for winner
    gen_code = generate_code(best["architecture"])

    # Store stats + loss plot + code for the winner 
    io_module.store_model_keeper(output_path, {
        "architecture":   best["architecture"],
        "metrics":        best["metrics"],
        "loss_history":   best["loss_history"],
        "model_id":       best["model_id"],
        "generated_code": gen_code,
    })

    # Also store keeper for all other models
    for r in results:
        if r["model_id"] == best_id:
            continue  
        io_module.store_model_keeper(output_path, {
            "architecture": r["architecture"],
            "metrics":      r["metrics"],
            "loss_history": r["loss_history"],
            "model_id":     r["model_id"],
        })

    print(f"\n[NAS] Done. Winner: {winner['model_id']} acc_val={winner['metrics'].get('acc_val', 0):.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python nas.py <config.yaml> [output_path]")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "outputs")
