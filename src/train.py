import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import os
import csv

from model import SelfPruningNet
from utils import plot_gates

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
        print(f"Lambda {lambd} - Epoch {epoch+1}/{epochs}")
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

if __name__ == "__main__":
    if not os.path.exists('results'):
        os.makedirs('results')

    lambdas = [0.0001, 0.001, 0.01]
    results = []
    
    for l in lambdas:
        acc, spa, model = train_and_evaluate(l, epochs=10)
        results.append({
            'lambda': l,
            'accuracy': acc,
            'sparsity': spa
        })
        plot_gates(model, l, f"results/gates_{l}.png")
        if l == 0.001:
            plot_gates(model, l, "results/plot.png")

    with open('results/results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['lambda', 'accuracy', 'sparsity'])
        writer.writeheader()
        writer.writerows(results)

    print("\nTraining complete. Results saved in results/")
