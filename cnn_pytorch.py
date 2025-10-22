import torch
import torch.nn as nn
import torch.optim as optim

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Convolutional layers to extract spatial features
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),  # First conv layer: 1 channel -> 32 filters
            nn.ReLU(),
            nn.MaxPool2d(2),   # Downsample: 28x28 -> 14x14
            nn.Conv2d(32, 64, 3, padding=1),  # Second conv layer: 32 -> 64 filters
            nn.ReLU(),
            nn.MaxPool2d(2)    # Downsample again: 14x14 -> 7x7
        )
        # Fully connected layers for classification
        self.fc = nn.Sequential(
            nn.Linear(64*7*7, 128),  # Flatten conv output to 128 hidden units
            nn.ReLU(),
            nn.Linear(128, 10)  # Output 10 class scores
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)  # Flatten for fully connected layers
        return self.fc(x)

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

def train_cnn(train_loader, val_loader, epochs=10, lr=0.01):
    """Train the CNN and return the trained model"""
    model = CNN()
    criterion = nn.CrossEntropyLoss()
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9)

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
    model = train_cnn(train_loader, val_loader)