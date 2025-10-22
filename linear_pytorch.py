import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange

class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # flatten 28x28 → 784
        return self.fc(x)

# --- Evaluate on validation set ---
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for X, y in loader:
            out = model(X)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total

# --- Training loop with progress and accuracy ---
def train_linear(train_loader, val_loader, epochs=10, lr=0.01):
    model = LinearModel()
    criterion = nn.CrossEntropyLoss()
    opt = optim.SGD(model.parameters(), lr=lr)

    for ep in trange(epochs, desc="Training Epochs"):
        model.train()
        total_loss = 0
        for X, y in train_loader:
            opt.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        val_acc = evaluate(model, val_loader)
        print(f"Epoch {ep+1}/{epochs}, Loss: {total_loss:.4f}, Val Acc: {val_acc:.4f}")

    print(f"Final Validation Accuracy: {val_acc:.4f}")
    return model

if __name__ == '__main__':
    from torch_data_loader import get_dataloaders
    train_loader, val_loader = get_dataloaders()
    model = train_linear(train_loader, val_loader)
