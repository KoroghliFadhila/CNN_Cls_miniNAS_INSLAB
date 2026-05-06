import torch
import torch.nn as nn

# Auto-generated winning architecture
config = {'input_shape': (1, 28, 28), 'hidden_layers': [{'type': 'Conv2d', 'filters': 3, 'kernel_size': (2, 2), 'strides': (1, 1), 'padding': 1}, {'type': 'Conv2d', 'filters': 3, 'kernel_size': (2, 2), 'strides': (1, 1), 'padding': 1}, {'type': 'Conv2d', 'filters': 3, 'kernel_size': (2, 2), 'strides': (1, 1), 'padding': 1}, {'type': 'Dropout', 'rate': 0.1}, {'type': 'MaxPool2d', 'pool_size': (2, 2), 'strides': (2, 2), 'padding': 0}, {'type': 'Dropout', 'rate': 0.1}, {'type': 'MaxPool2d', 'pool_size': (2, 2), 'strides': (2, 2), 'padding': 0}], 'mlp_units': 0, 'output_units': 10, 'output_activation': 'none'}

class WinningCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        layers.append(nn.Conv2d(1, 3, kernel_size=(2, 2), stride=(1, 1), padding=1))
        layers.append(nn.Conv2d(3, 3, kernel_size=(2, 2), stride=(1, 1), padding=1))
        layers.append(nn.Conv2d(3, 3, kernel_size=(2, 2), stride=(1, 1), padding=1))
        layers.append(nn.Dropout(p=0.1))
        layers.append(nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)))
        layers.append(nn.Dropout(p=0.1))
        layers.append(nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)))
        self.features = nn.Sequential(*layers)
        dummy = torch.zeros(1, *(1, 28, 28))
        with torch.no_grad():
            flat = self.features(dummy).view(1, -1).shape[1]
        self.mlp = None
        self.out = nn.Linear(flat, 10)

    def forward(self, x):
        x = self.features(x).view(x.size(0), -1)
        if self.mlp: x = self.mlp(x)
        return self.out(x)

model = WinningCNN()
print(model)