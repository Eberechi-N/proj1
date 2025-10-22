import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score
from data_loader import create_partitions

class KNNClassifier:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        """Store training data - KNN is a lazy learner so no actual training happens"""
        self.X_train = X.reshape(X.shape[0], -1)  # Flatten images to vectors
        self.y_train = y

    def predict(self, X):
        """Classify each sample by finding k nearest neighbors and voting"""
        X_flat = X.reshape(X.shape[0], -1)
        y_pred = []
        for i, x in enumerate(tqdm(X_flat)):
            # Calculate distance to all training samples
            dists = np.linalg.norm(self.X_train - x, axis=1)
            # Get indices of k closest neighbors
            idx = np.argsort(dists)[:self.k]
            k_labels = self.y_train[idx]
            # Majority vote among neighbors
            vals, counts = np.unique(k_labels, return_counts=True)
            y_pred.append(vals[np.argmax(counts)])
        return np.array(y_pred)

if __name__ == '__main__':
    # Load the preprocessed train and validation sets
    data_tr = np.load('data/mnist_train.npz')
    data_val = np.load('data/mnist_val.npz')
    X_train, y_train = data_tr['X'], data_tr['y']
    X_val, y_val = data_val['X'], data_val['y']

    # Try different values of k to see what works best
    for k in [1, 3, 5]:
        model = KNNClassifier(k=k)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        print(f'K={k} accuracy:', accuracy_score(y_val, preds))