import os
import time
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm 

def load_images_from_folder(root_dir, img_size=(28,28)):
    images, labels = [], []
    all_folders = sorted(os.listdir(root_dir))
    print(f"Loading images from {root_dir} ...")

    for label in all_folders:
        lab_dir = os.path.join(root_dir, label)
        if not os.path.isdir(lab_dir):
            continue
        files = [f for f in os.listdir(lab_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))]
        print(f"  → Loading {len(files)} images for label {label}")
        for fname in tqdm(files, desc=f"Label {label}", leave=False):
            path = os.path.join(lab_dir, fname)
            img = Image.open(path).convert('L').resize(img_size)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            images.append(arr)
            labels.append(int(label))

    images = np.stack(images)
    labels = np.array(labels)
    print(f"Loaded {len(images)} total images.")
    return images, labels

def create_partitions(raw_dir='data_raw', out_dir='data', train_frac=0.8, seed=42):
    start_time = time.time()
    X, y = load_images_from_folder(raw_dir)
    X_train, X_val, y_train, y_val = train_test_split(X, y, train_size=train_frac, stratify=y, random_state=seed)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(f'{out_dir}/mnist_train.npz', X=X_train, y=y_train)
    np.savez_compressed(f'{out_dir}/mnist_val.npz', X=X_val, y=y_val)
    elapsed = time.time() - start_time
    print(f"\n✅ Train/Val partitions created in '{out_dir}'")
    print(f"   Train: {len(X_train)} images | Val: {len(X_val)} images")
    print(f"   Time elapsed: {elapsed:.2f} seconds")

if __name__ == '__main__':
    create_partitions()
