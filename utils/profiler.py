import torch
import time


def evaluate_efficiency(model, device):
    """Measures inference latency and model size (Objective 3)"""
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    
    # Measure latency
    start_time = time.time()
    with torch.no_grad():
        for _ in range(100): # Run 100 times for average
            _ = model(dummy_input)
    latency = (time.time() - start_time) / 100
    
    # Measure parameters
    params = sum(p.numel() for p in model.parameters()) / 1e6 # In Millions
    
    return latency, params
