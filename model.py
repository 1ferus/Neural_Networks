import torch
import torch.nn as nn

class DynamicMLP(nn.Module):
    def __init__(self, input_size=28*28, output_size=10, hidden_size=64, num_layers=2, dropout_rate=0.2):
        super().__init__()
        self.flatten = nn.Flatten()
        
        layers = []
        in_features = input_size
        
        for _ in range(num_layers):
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size)) # ДОБАВИЛИ BatchNorm
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))    # ДОБАВИЛИ Dropout
            in_features = hidden_size
            
        layers.append(nn.Linear(in_features, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x = self.flatten(x)
        return self.network(x)