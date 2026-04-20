import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os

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

def train_and_evaluate(lambd, epochs=10, batch_size=128, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)

    model = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            
            class_loss = criterion(outputs, labels)
            sparsity_loss = model.get_sparsity_loss()
            total_loss = class_loss + lambd * (sparsity_loss / 1e6)
            
            total_loss.backward()
            optimizer.step()

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    sparsity = model.calculate_total_sparsity()
    
    return accuracy, sparsity, model

def plot_gates(model, lambd):
    gate_values = []
    with torch.no_grad():
        for layer in model.layers:
            if isinstance(layer, PrunableLinear):
                gates = torch.sigmoid(layer.gate_scores).cpu().numpy().flatten()
                gate_values.extend(gates)
    
    plt.figure(figsize=(10, 6))
    plt.hist(gate_values, bins=100, color='royalblue', alpha=0.7)
    plt.title(f"Gate Distribution (Lambda: {lambd})")
    plt.xlabel("Gate Value")
    plt.ylabel("Count")
    plt.savefig(f"gates_{lambd}.png")
    plt.close()

if __name__ == "__main__":
    lambdas = [0.0001, 0.001, 0.01]
    results = []
    
    for l in lambdas:
        acc, spa, model = train_and_evaluate(l, epochs=10)
        results.append((l, acc, spa))
        plot_gates(model, l)

    print(f"\n{'Lambda':<10} | {'Accuracy':<10} | {'Sparsity':<10}")
    for l, acc, spa in results:
        print(f"{l:<10} | {acc:<10.2f} | {spa:<10.2f}")
