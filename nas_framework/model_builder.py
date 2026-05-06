import torch
import torch.nn as nn

ACTIVATION_MAP = {
    "relu":    nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "tanh":    nn.Tanh,
    "softmax": lambda: nn.Softmax(dim=1),
}

REQUIRED_KEYS = {"input_shape", "hidden_layers", "mlp_units", "output_units", "output_activation"}


def build_conv2d(cfg, in_ch):
    for k in ("filters", "kernel_size"):
        if k not in cfg: raise KeyError(f"Conv2d missing '{k}'")
    layers = [nn.Conv2d(in_ch, cfg["filters"], cfg["kernel_size"],
                        stride=cfg.get("strides", (1,1)), padding=cfg.get("padding", 0))]
    if cfg.get("activation") in ACTIVATION_MAP:
        layers.append(ACTIVATION_MAP[cfg["activation"]]())
    return layers, cfg["filters"]

def build_avgpool2d(cfg, in_ch):
    return [nn.AvgPool2d(cfg.get("pool_size",(2,2)),
                         stride=cfg.get("strides"), padding=cfg.get("padding",0))], in_ch

def build_maxpool2d(cfg, in_ch):
    return [nn.MaxPool2d(cfg.get("pool_size",(2,2)),
                         stride=cfg.get("strides"), padding=cfg.get("padding",0))], in_ch

def build_dropout(cfg, in_ch):
    if "rate" not in cfg: raise KeyError("Dropout missing 'rate'")
    return [nn.Dropout(p=cfg["rate"])], in_ch

def build_batchnorm(cfg, in_ch):
    return [nn.BatchNorm2d(in_ch)], in_ch

def build_relu(cfg, in_ch):
    return [nn.ReLU()], in_ch


LAYER_BUILDERS = {
    "Conv2d":    build_conv2d,
    "AvgPool2d": build_avgpool2d,
    "MaxPool2d": build_maxpool2d,
    "Dropout":   build_dropout,
    "BatchNorm": build_batchnorm,
    "ReLU":      build_relu,
}


def ValidateConfig(config):
    missing = REQUIRED_KEYS - config.keys()
    if missing: raise KeyError(f"Missing config keys: {missing}")

def CreateInputLayer(config):
    return config["input_shape"][0]

def ProcessHiddenLayers(config):
    in_ch, layers = CreateInputLayer(config), []
    for layer_cfg in config["hidden_layers"]:
        ltype = layer_cfg.get("type")
        if ltype not in LAYER_BUILDERS: raise ValueError(f"Unknown layer type: '{ltype}'")
        built, in_ch = LAYER_BUILDERS[ltype](layer_cfg, in_ch)
        layers.extend(built)
    return layers

def AddFlattenLayer(config, feature_layers):
    dummy = torch.zeros(1, *config["input_shape"])
    with torch.no_grad():
        try:
            out = nn.Sequential(*feature_layers)(dummy)
            flat = out.view(1, -1).shape[1]
            if flat <= 0:
                raise ValueError("Flat size is 0 — spatial dimensions collapsed")
            return flat
        except Exception as e:
            raise ValueError(f"Feature layers produced invalid output: {e}")

def CheckMLPUnits(config):
    return config["mlp_units"] > 0

def AddMLPLayer(flatten_size, config):
    return nn.Sequential(nn.Linear(flatten_size, config["mlp_units"]), nn.ReLU())

def AddOutputLayer(output_in, config):
    return nn.Linear(output_in, config["output_units"])


class CNNModel(nn.Module):
    def __init__(self, feature_layers, mlp_layer, output_layer, out_activation):
        super().__init__()
        self.features       = nn.Sequential(*feature_layers)
        self.mlp            = mlp_layer
        self.output         = output_layer
        self.out_activation = out_activation

    def forward(self, x):
        x = self.features(x).view(x.size(0), -1)
        if self.mlp:       x = self.mlp(x)
        x = self.output(x)
        if self.out_activation: x = self.out_activation(x)
        return x


def build_model(config):
    ValidateConfig(config)
    feature_layers = ProcessHiddenLayers(config)
    flatten_size   = AddFlattenLayer(config, feature_layers)
    mlp_layer, output_in = None, flatten_size
    if CheckMLPUnits(config):
        mlp_layer = AddMLPLayer(flatten_size, config)
        output_in = config["mlp_units"]
    output_layer   = AddOutputLayer(output_in, config)
    out_activation = (ACTIVATION_MAP[config["output_activation"]]()
                      if config["output_activation"] in ACTIVATION_MAP else None)
    return CNNModel(feature_layers, mlp_layer, output_layer, out_activation)

def safe_build_model(config):
    try:    return build_model(config), None
    except KeyError   as e: return None, f"[Config Error] {e}"
    except ValueError as e: return None, f"[Layer Error] {e}"
    except Exception  as e: return None, f"[Unexpected Error] {e}"


def generate_code(config: dict) -> str:
    lines = [
        "import torch",
        "import torch.nn as nn",
        "",
        "# Auto-generated winning architecture",
        "config = " + repr(config),
        "",
        "class WinningCNN(nn.Module):",
        "    def __init__(self):",
        "        super().__init__()",
        "        layers = []",
    ]
    in_ch = config['input_shape'][0]
    for layer_cfg in config["hidden_layers"]:
        lt = layer_cfg.get("type")
        if lt == "Conv2d":
            f = layer_cfg['filters']
            k = layer_cfg['kernel_size']
            s = layer_cfg.get('strides', (1,1))
            p = layer_cfg.get('padding', 0)
            lines.append(f"        layers.append(nn.Conv2d({in_ch}, {f}, kernel_size={k}, stride={s}, padding={p}))")
            if layer_cfg.get("activation") in ("relu", "ReLU"):
                lines.append("        layers.append(nn.ReLU())")
            in_ch = f
        elif lt == "MaxPool2d":
            ps = layer_cfg.get('pool_size', (2,2))
            st = layer_cfg.get('strides', None)
            lines.append(f"        layers.append(nn.MaxPool2d(kernel_size={ps}, stride={st}))")
        elif lt == "AvgPool2d":
            ps = layer_cfg.get('pool_size', (2,2))
            st = layer_cfg.get('strides', None)
            lines.append(f"        layers.append(nn.AvgPool2d(kernel_size={ps}, stride={st}))")
        elif lt == "Dropout":
            lines.append(f"        layers.append(nn.Dropout(p={layer_cfg['rate']}))")
        elif lt == "BatchNorm":
            lines.append(f"        layers.append(nn.BatchNorm2d({in_ch}))")
        elif lt == "ReLU":
            lines.append("        layers.append(nn.ReLU())")

    mlp = config.get("mlp_units", 0)
    out = config.get("output_units", 10)
    lines += [
        "        self.features = nn.Sequential(*layers)",
        f"        dummy = torch.zeros(1, *{config['input_shape']})",
        "        with torch.no_grad():",
        "            flat = self.features(dummy).view(1, -1).shape[1]",
    ]
    if mlp > 0:
        lines += [
            f"        self.mlp = nn.Sequential(nn.Linear(flat, {mlp}), nn.ReLU())",
            f"        self.out = nn.Linear({mlp}, {out})",
        ]
    else:
        lines += [
            "        self.mlp = None",
            f"        self.out = nn.Linear(flat, {out})",
        ]
    lines += [
        "",
        "    def forward(self, x):",
        "        x = self.features(x).view(x.size(0), -1)",
        "        if self.mlp: x = self.mlp(x)",
        "        return self.out(x)",
        "",
        "model = WinningCNN()",
        "print(model)",
    ]
    return "\n".join(lines)
