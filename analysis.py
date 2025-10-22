import numpy as np
import torch
from tqdm import trange

from linear_numpy import LinearClassifier, evaluate as eval_linear
from naive_bayes_numpy import BernoulliNB
from linear_pytorch import LinearModel
from mlp_pytorch import MLP
from cnn_pytorch import CNN
from visualize import plot_confusion, show_linear_weights, show_nb_maps

# Load the MNIST training and validation sets
data_train = np.load("data/mnist_train.npz")
data_val = np.load("data/mnist_val.npz")

X_train, y_train = data_train["X"], data_train["y"]
X_val, y_val = data_val["X"], data_val["y"]

# First model: simple linear classifier using just numpy
# 784 inputs (28x28 flattened images), 10 outputs (digits 0-9)
linear_model = LinearClassifier(784, 10)
linear_model.train(X_train, y_train, lr=0.01, epochs=50)
y_pred_linear = linear_model.predict(X_val)
acc_linear = (y_pred_linear == y_val).mean()
print(f"\nLinear NumPy Validation Accuracy: {acc_linear:.4f}")

# Visualize what went wrong and what the model learned
plot_confusion(y_val, y_pred_linear, "Linear NumPy Confusion Matrix")
show_linear_weights(linear_model.W)

# Try a probabilistic approach - treats each pixel as independent
nb_model = BernoulliNB(alpha=1.0)  # alpha=1.0 for Laplace smoothing
nb_model.fit(X_train, y_train)
y_pred_nb = nb_model.predict(X_val)
acc_nb = (y_pred_nb == y_val).mean()
print(f"\nNaive Bayes Validation Accuracy: {acc_nb:.4f}")

# Check confusion matrix and learned probabilities
plot_confusion(y_val, y_pred_nb, "Naive Bayes Confusion Matrix")
show_nb_maps(nb_model.feature_prob_)

# PyTorch needs tensors and expects a channel dimension for images
def prepare_torch_data(X, y, batch_size=64):
    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # Add channel dim
    y_t = torch.tensor(y, dtype=torch.long)
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    # Shuffle=True helps the model generalize better
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader

train_loader = prepare_torch_data(X_train, y_train)
val_loader = prepare_torch_data(X_val, y_val)

# Same linear model but in PyTorch - should get similar results to numpy version
linear_pt_model = LinearModel()
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(linear_pt_model.parameters(), lr=0.01)

# Training loop - 10 epochs should be enough for a linear model
for ep in trange(10, desc="Linear PyTorch"):
    linear_pt_model.train()
    for X, y in train_loader:
        optimizer.zero_grad()  # Clear gradients from last step
        out = linear_pt_model(X)
        loss = criterion(out, y)
        loss.backward()  # Compute gradients
        optimizer.step()  # Update weights

# Evaluate on validation set
linear_pt_model.eval()
with torch.no_grad():  # Don't compute gradients during evaluation
    X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val, dtype=torch.long)
    preds = linear_pt_model(X_val_t).argmax(dim=1).numpy()
acc_linear_pt = (preds == y_val).mean()
print(f"\nLinear PyTorch Validation Accuracy: {acc_linear_pt:.4f}")
plot_confusion(y_val, preds, "Linear PyTorch Confusion Matrix")

# Now try a multi-layer perceptron - adds nonlinearity so should do better
mlp_model = MLP()
optimizer = torch.optim.SGD(mlp_model.parameters(), lr=0.01)
criterion = torch.nn.CrossEntropyLoss()

for ep in trange(10, desc="MLP PyTorch"):
    mlp_model.train()
    for X, y in train_loader:
        optimizer.zero_grad()
        out = mlp_model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

# Check how much the MLP improves over linear
mlp_model.eval()
with torch.no_grad():
    preds = mlp_model(X_val_t).argmax(dim=1).numpy()
acc_mlp = (preds == y_val).mean()
print(f"\nMLP PyTorch Validation Accuracy: {acc_mlp:.4f}")
plot_confusion(y_val, preds, "MLP PyTorch Confusion Matrix")

# Finally, a CNN - should work best since it can learn spatial features
cnn_model = CNN()
optimizer = torch.optim.SGD(cnn_model.parameters(), lr=0.01, momentum=0.9)
criterion = torch.nn.CrossEntropyLoss()

for ep in trange(10, desc="CNN PyTorch"):
    cnn_model.train()
    for X, y in train_loader:
        optimizer.zero_grad()
        out = cnn_model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

# CNN should give us the best accuracy
cnn_model.eval()
with torch.no_grad():
    preds = cnn_model(X_val_t).argmax(dim=1).numpy()
acc_cnn = (preds == y_val).mean()
print(f"\nCNN PyTorch Validation Accuracy: {acc_cnn:.4f}")
plot_confusion(y_val, preds, "CNN PyTorch Confusion Matrix")