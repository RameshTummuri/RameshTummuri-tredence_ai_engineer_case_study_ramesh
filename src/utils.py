import torch
import matplotlib.pyplot as plt
from model import PrunableLinear

def plot_gates(model, lambd, save_path):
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
    plt.savefig(save_path)
    plt.close()
