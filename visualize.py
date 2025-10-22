import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ------------------------
# Confusion Matrix
# ------------------------
def plot_confusion(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.arange(10))
    disp.plot(cmap='Blues')
    plt.title(title)
    plt.show()
    return cm

# ------------------------
# Linear Classifier weights
# ------------------------
def show_linear_weights(W):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(W[i].reshape(28, 28), cmap='gray')
        ax.set_title(f'Class {i}')
        ax.axis('off')
    plt.show()

# ------------------------
# Naive Bayes probability maps
# ------------------------
def show_nb_maps(p_map):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(p_map[i].reshape(28, 28), cmap='hot')
        ax.set_title(f'Class {i}')
        ax.axis('off')
    plt.show()

# ------------------------
# Display sample images
# ------------------------
def show_sample_images(X, y, num=10):
    fig, axes = plt.subplots(1, num, figsize=(15, 2))
    for i in range(num):
        axes[i].imshow(X[i], cmap='gray')
        axes[i].set_title(f"Label: {y[i]}")
        axes[i].axis('off')
    plt.show()
