import json, os

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy, MulticlassPrecision, MulticlassRecall, MulticlassF1Score

from utils.data_loader import COCOTrafficDataset, get_transforms
from utils.models import TrafficModelFactory
from utils.profiler import evaluate_efficiency

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    for imgs, users, weather, anomalies in loader:
        imgs, users = imgs.to(device), users.to(device)
        weather, anomalies = weather.to(device), anomalies.to(device)

        optimizer.zero_grad()
        out_u, out_w, out_a = model(imgs)
        
        # Multi-task loss calculation
        loss = criterion(out_u, users) + 0.5*criterion(out_w, weather) + 0.5*criterion(out_a, anomalies)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / len(loader)

def validate(model, loader, criterion, device, num_classes):
    model.eval()

    # Initialize metrics for road user identification
    acc_m = MulticlassAccuracy(num_classes=num_classes).to(device)
    pre_m = MulticlassPrecision(num_classes=num_classes).to(device)
    rec_m = MulticlassRecall(num_classes=num_classes).to(device)
    f1_m  = MulticlassF1Score(num_classes=num_classes).to(device)
    
    val_loss = 0.0
    with torch.no_grad():
        for imgs, users, weather, anomalies in loader:
            imgs, users = imgs.to(device), users.to(device)
            weather, anomalies = weather.to(device), anomalies.to(device)

            out_u, out_w, out_a = model(imgs)
            loss = criterion(out_u, users) + 0.5*criterion(out_w, weather) + 0.5*criterion(out_a, anomalies)
            val_loss += loss.item()

            # Update metrics for road user identification
            acc_m.update(out_u, users)
            pre_m.update(out_u, users)
            rec_m.update(out_u, users)
            f1_m.update(out_u, users)

    return {
        "loss": val_loss / len(loader),
        "acc": acc_m.compute().item(),
        "precision": pre_m.compute().item(),
        "recall": rec_m.compute().item(),
        "f1": f1_m.compute().item()
    }

def run_experiment(model_name, use_pretrained, epochs=15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 13 # Per COCO categories
    
    # 1. Data setup
    train_ds = COCOTrafficDataset('dataset', 'train', transform=get_transforms())
    val_ds = COCOTrafficDataset('dataset', 'valid', transform=get_transforms())
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16)

    # Model & Efficiency check 
    model = TrafficModelFactory(model_name=model_name, pretrained=use_pretrained, num_user_classes=num_classes).to(device)
    latency, params = evaluate_efficiency(model, device)

    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [], "val_loss": [], 
        "val_acc": [], "val_precision": [], "val_recall": [], "val_f1": [],
        "latency_ms": latency*1000, "params_m": params
    }

    # Training loop
    for epoch in range(epochs):
        t_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        v_metrics = validate(model, val_loader, criterion, device, num_classes)

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_metrics["loss"])
        history["val_acc"].append(v_metrics["acc"])
        history["val_precision"].append(v_metrics["precision"])
        history["val_recall"].append(v_metrics["recall"])
        history["val_f1"].append(v_metrics["f1"])

        print(f"[{model_name}] Ep {epoch+1}: T-Loss: {t_loss:.3f} | V-Loss: {v_metrics['loss']:.3f} | V-Acc: {v_metrics['acc']:.3f}")

    # Save results
    tag = "pretrained" if use_pretrained else "scratch"
    os.makedirs('outputs', exist_ok=True)
    with open(f"outputs/{model_name}_{tag}_stats.json", "w") as f:
        json.dump(history, f)


if __name__ == "__main__":
    architectures = ['resnet50', 'efficientnet_b0', 'mobilenetv3_large_100', 'vit_tiny_patch16_224', 'xception']
    
    for arch in architectures:
        run_experiment(arch, use_pretrained=True, epochs=2)  # Short epochs for demo
        run_experiment(arch, use_pretrained=False, epochs=2) # Short epochs for demo
