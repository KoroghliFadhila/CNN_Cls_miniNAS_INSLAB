from abc import ABC, abstractmethod
import torch
import torch.nn as nn
import time


class ValidationStrategy(ABC):
    @abstractmethod
    def validate(self, architecture: dict) -> dict:
        pass


class FullTraining(ValidationStrategy):

    def __init__(self, config: dict, train_loader, val_loader):
        self.optimizer_name   = config.get("optimizer", "Adam")
        self.optimizer_params = config.get("optimizer_params", {"lr": 0.001})
        self.epochs           = config.get("epochs", 10)
        self.metrics_list     = config.get("metrics", ["acc_val"])
        self.train_loader     = train_loader
        self.val_loader       = val_loader
        self.device           = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def validate(self, architecture: dict) -> dict:
        from nas_framework.model_builder import safe_build_model

        model, err = safe_build_model(architecture)
        if err:
            print(f"    [Skip] Cannot build model: {err}")
            return {"model": None, "metrics": {}, "loss_history": [], "error": err}

        model     = model.to(self.device)
        criterion = nn.CrossEntropyLoss()
        opt_cls   = getattr(torch.optim, self.optimizer_name)
        optimizer = opt_cls(model.parameters(), **self.optimizer_params)

        loss_history = []
        start = time.time()

        for epoch in range(self.epochs):
            model.train()
            total_loss = 0.0
            for xb, yb in self.train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                try:
                    out  = model(xb)
                    loss = criterion(out, yb)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                except Exception as e:
                    print(f"    [Warning] Forward pass error: {e}")
                    return {"model": None, "metrics": {}, "loss_history": [], "error": str(e)}
            avg_loss = total_loss / len(self.train_loader)
            loss_history.append(avg_loss)
            print(f"    Epoch [{epoch+1}/{self.epochs}] Loss: {avg_loss:.4f}")

        runtime = time.time() - start

        metrics = {}
        if "acc_val" in self.metrics_list:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for xb, yb in self.val_loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    try:
                        preds    = model(xb).argmax(dim=1)
                        correct += (preds == yb).sum().item()
                        total   += yb.size(0)
                    except:
                        pass
            metrics["acc_val"] = correct / total if total > 0 else 0.0

        if "runtime" in self.metrics_list:
            metrics["runtime"] = runtime
        else:
            metrics["runtime"] = runtime 

        return {
            "model":        model,
            "metrics":      metrics,
            "loss_history": loss_history,
        }
