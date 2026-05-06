from abc import ABC, abstractmethod
from itertools import product


class SearchSpace(ABC):
    @abstractmethod
    def define_space(self, parameters: dict) -> dict:
        """Return a dict mapping architecture_id -> architecture dict."""
        pass


class LayersBased(SearchSpace):
    """
    Generates all valid architecture dicts in WS01 config format.
    Validity rules:
    - No two consecutive Dropout layers.
    - No two consecutive MaxPool2d layers.
    - No two consecutive ReLU layers.
    - MaxPool2d and Dropout cannot be the first layer.
    - At least one Conv2d before MaxPool2d or ReLU.
    """

    def define_space(self, parameters: dict) -> dict:
        layers_types  = parameters.get("layers_types", ["Conv2d", "MaxPool2d", "ReLU"])
        layers_counts = parameters.get("layers_count", [3])
        channels_opts = parameters.get("channels", [8])
        kernel_opts   = parameters.get("kernel", [3])
        padding_opts  = parameters.get("padding", [0])
        last_hid_opts = parameters.get("last_hid_mlp", [0])
        dropout_rates = parameters.get("dropout_rates", [0.2])

        all_archs = {}
        idx = 0

        for n_layers, channels, kernel, padding, last_hid, dr in product(
            layers_counts, channels_opts, kernel_opts, padding_opts, last_hid_opts, dropout_rates
        ):
            for seq in self._valid_sequences(layers_types, n_layers):
                hidden_layers = []
                in_ch = 1
                for lt in seq:
                    if lt == "Conv2d":
                        hidden_layers.append({
                            "type": "Conv2d",
                            "filters": channels,
                            "kernel_size": (kernel, kernel),
                            "strides": (1, 1),
                            "padding": padding
                        })
                        in_ch = channels
                    elif lt == "MaxPool2d":
                        hidden_layers.append({
                            "type": "MaxPool2d",
                            "pool_size": (2, 2),
                            "strides": (2, 2),
                            "padding": 0
                        })
                    elif lt == "ReLU":
                        hidden_layers.append({"type": "ReLU"})
                    elif lt == "Dropout":
                        hidden_layers.append({
                            "type": "Dropout",
                            "rate": dr
                        })

                arch = {
                    "input_shape": (1, 28, 28),
                    "hidden_layers": hidden_layers,
                    "mlp_units": last_hid,
                    "output_units": 10,
                    "output_activation": "none",
                }
                all_archs[f"arch_{idx:04d}"] = arch
                idx += 1

        print(f"[SearchSpace] Total valid architectures: {len(all_archs)}")
        return all_archs

    def _valid_sequences(self, layer_types, length):
        if length == 0:
            yield []
            return
        for seq in self._valid_sequences(layer_types, length - 1):
            for lt in layer_types:
                # No two consecutive Dropout layers
                if lt == "Dropout" and seq and seq[-1] == "Dropout":
                    continue
                # No two consecutive MaxPool2d layers (spatial dimensions collapse)
                if lt == "MaxPool2d" and seq and seq[-1] == "MaxPool2d":
                    continue
                # No two consecutive ReLU layers (useless)
                if lt == "ReLU" and seq and seq[-1] == "ReLU":
                    continue
                # MaxPool2d and Dropout cannot be the first layer
                if lt in ("MaxPool2d", "Dropout") and not seq:
                    continue
                # Must have at least one Conv2d before MaxPool2d or ReLU
                if lt in ("MaxPool2d", "ReLU") and "Conv2d" not in seq:
                    continue
                yield seq + [lt]