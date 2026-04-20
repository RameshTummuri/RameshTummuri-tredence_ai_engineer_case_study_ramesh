import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / np.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)
        nn.init.constant_(self.gate_scores, 2.0)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_sparsity(self, threshold=1e-2):
        gates = torch.sigmoid(self.gate_scores)
        pruned_count = (gates < threshold).float().sum().item()
        total_count = gates.numel()
        return pruned_count, total_count

class SelfPruningNet(nn.Module):
    def __init__(self, input_size=3072, hidden_sizes=[512, 256], num_classes=10):
        super(SelfPruningNet, self).__init__()
        
        self.layers = nn.ModuleList()
        last_size = input_size
        
        for hs in hidden_sizes:
            self.layers.append(PrunableLinear(last_size, hs))
            last_size = hs
            
        self.layers.append(PrunableLinear(last_size, num_classes))

    def forward(self, x):
        x = x.view(x.size(0), -1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x

    def get_sparsity_loss(self):
        sparsity_loss = 0
        for layer in self.layers:
            if isinstance(layer, PrunableLinear):
                sparsity_loss += torch.sigmoid(layer.gate_scores).sum()
        return sparsity_loss

    def calculate_total_sparsity(self, threshold=1e-2):
        total_pruned = 0
        total_weights = 0
        for layer in self.layers:
            if isinstance(layer, PrunableLinear):
                pruned, total = layer.get_sparsity(threshold)
                total_pruned += pruned
                total_weights += total
        return (total_pruned / total_weights) * 100
