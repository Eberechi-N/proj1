import torch
import torch.nn as nn
import torch.optim as optim

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        # Simple feedforward network with two hidden layers
        self.net = nn.Sequential(
            nn.Linear(784, 256),  # First hidden layer
            nn.ReLU(),
            nn.Linear(256, 128),  # Second hidden layer
            nn.ReLU(),
            nn.Linear(128, 10)  # Output layer for 10 classes
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten each 28x28 image to 784 features
        return self.net(x)

def evaluate(model, loader):
    """Calculate accuracy on a given dataset"""
    model.eval()
    correct = total = 0
    with torch.no_grad():  # No gradients needed for evaluation
        for X, y in loader:
            out = model(X)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total

def train_mlp(train_loader, val_loader, epochs=10, lr=0.01):
    """Train the MLP and return the trained model"""
    model = MLP()
    criterion = nn.CrossEntropyLoss()
    opt = optim.SGD(model.parameters(), lr=lr)

    for ep in range(epochs):
        model.train()
        total_loss = 0
        # Train on all batches
        for X, y in train_loader:
            opt.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        # Check validation accuracy after each epoch
        val_acc = evaluate(model, val_loader)
        print(f"Epoch {ep+1}/{epochs}, Loss: {total_loss:.4f}, Val Acc: {val_acc:.4f}")

    return model

if __name__ == '__main__':
    from torch_data_loader import get_dataloaders
    train_loader, val_loader = get_dataloaders()
    model = train_mlp(train_loader, val_loader)