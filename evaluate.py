import json, glob, os
import matplotlib.pyplot as plt


def plot_training_curves():
    files = glob.glob("outputs/*_stats.json")
    
    for file in files:
        with open(file, 'r') as f:
            data = json.load(f)
        
        name = os.path.basename(file).replace("_stats.json", "")
        epochs = range(1, len(data['train_loss']) + 1)

        # Create one figure per model to show Train vs Val
        plt.figure(figsize=(12, 4))
        
        # Loss Plot
        plt.subplot(1, 2, 1)
        plt.plot(epochs, data['train_loss'], label='Train Loss')
        plt.plot(epochs, data['val_loss'], label='Val Loss')
        plt.title(f'{name}: Loss')
        plt.legend()

        # Accuracy/F1 Plot
        plt.subplot(1, 2, 2)
        plt.plot(epochs, data['val_acc'], label='Val Acc')
        plt.plot(epochs, data['val_f1'], label='Val F1')
        plt.title(f'{name}: Metrics')
        plt.legend()

        plt.tight_layout()
        plt.savefig(f"outputs/{name}_curves.png")
        plt.close()

if __name__ == "__main__":
    plot_training_curves()
