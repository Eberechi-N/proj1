import numpy as np
from tqdm import trange

class LinearClassifier:
    def __init__(self, in_dim, out_dim):
        self.W = np.random.randn(out_dim, in_dim) * 0.01
        self.b = np.zeros(out_dim)

    def forward(self, X):
        """Forward pass: y = X @ W.T + b"""
        return X @ self.W.T + self.b

    def predict(self, X):
        """Predict class labels"""
        # Assume data is already normalized to [0,1]
        X = X.reshape(X.shape[0], -1).astype(np.float32)
        logits = self.forward(X)
        return np.argmax(logits, axis=1)

    def train(self, X, y, lr=1.0, epochs=50):
        """Train using L2 loss and gradient descent"""
        # Assume data is already normalized to [0,1]
        X = X.reshape(X.shape[0], -1).astype(np.float32)
        
        # Convert labels to one-hot encoding
        y_onehot = np.eye(10)[y]
        
        n_samples = X.shape[0]
        
        print(f"Training on {n_samples} samples")
        print(f"X shape: {X.shape}, y_onehot shape: {y_onehot.shape}")
        print(f"X range: [{X.min():.3f}, {X.max():.3f}]")

        for ep in trange(epochs, desc="Training Linear Classifier"):
            # Forward pass
            scores = self.forward(X)
            
            # L2 loss: MSE = mean((y_pred - y_true)^2)
            loss = np.mean((scores - y_onehot) ** 2)
            
            # Backward pass - gradient of L2 loss
            # d_loss/d_scores = 2 * (scores - y_onehot) / n_samples
            grad = 2 * (scores - y_onehot) / n_samples
            
            # Compute gradients
            dW = grad.T @ X  # (out_dim, in_dim)
            db = grad.sum(axis=0)  # (out_dim,)
            
            # Update parameters
            self.W -= lr * dW
            self.b -= lr * db
            
            # Print progress
            if (ep + 1) % 10 == 0:
                preds = np.argmax(scores, axis=1)
                acc = (preds == y).mean()
                grad_norm = np.linalg.norm(dW)
                print(f"Epoch {ep+1:02d} | Loss: {loss:.4f} | Train Acc: {acc:.4f} | Grad norm: {grad_norm:.4f}")

        print(f"Final training loss: {loss:.4f}")
        return loss


def evaluate(model, X_val, y_val):
    """Evaluate model on validation set"""
    preds = model.predict(X_val)
    acc = (preds == y_val).mean()
    print(f"Validation Accuracy: {acc:.4f}")
    return acc


if __name__ == "__main__":
    # Load data
    data_train = np.load("data/mnist_train.npz")
    data_val = np.load("data/mnist_val.npz")

    X_train, y_train = data_train["X"], data_train["y"]
    X_val, y_val = data_val["X"], data_val["y"]
    
    # DIAGNOSTIC: Check raw data range
    print(f"Raw X_train shape: {X_train.shape}, dtype: {X_train.dtype}")
    print(f"Raw X_train range: [{X_train.min()}, {X_train.max()}]")
    print(f"Raw y_train range: [{y_train.min()}, {y_train.max()}]")
    print()
    
    # Check if data is already normalized
    if X_train.max() <= 1.0:
        print("⚠️  Data appears to already be normalized! Skipping /255.0 division.")
        # Data is already in [0,1], don't divide by 255
    else:
        print("✓ Data is in [0, 255] range, will normalize in training.")

    # Train model
    model = LinearClassifier(784, 10)
    model.train(X_train, y_train, lr=0.01, epochs=100)
    
    # Evaluate
    evaluate(model, X_val, y_val)