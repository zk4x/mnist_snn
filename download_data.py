import os
import gzip
import struct
import numpy as np
import urllib.request
from safetensors.torch import save_file, load_file
import torch

DATA_DIR = "./data/MNIST/raw"
SAFETENSORS_PATH = "mnist.safetensors"

BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"

FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

def download_gz():
    os.makedirs(DATA_DIR, exist_ok=True)
    for f in FILES:
        path = os.path.join(DATA_DIR, f)
        if not os.path.exists(path):
            url = BASE_URL + f
            print(f"Downloading {f}...")
            urllib.request.urlretrieve(url, path)

def load_mnist_images(path):
    with gzip.open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(num, rows, cols).astype(np.float32) / 255.0

def load_mnist_labels(path):
    with gzip.open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)

def build_safetensors():
    if os.path.exists(SAFETENSORS_PATH):
        return

    download_gz()

    train_images = load_mnist_images(os.path.join(DATA_DIR, "train-images-idx3-ubyte.gz"))
    train_labels = load_mnist_labels(os.path.join(DATA_DIR, "train-labels-idx1-ubyte.gz"))
    test_images = load_mnist_images(os.path.join(DATA_DIR, "t10k-images-idx3-ubyte.gz"))
    test_labels = load_mnist_labels(os.path.join(DATA_DIR, "t10k-labels-idx1-ubyte.gz"))

    mean = 0.1307
    std = 0.3081
    train_images = (train_images - mean) / std
    test_images = (test_images - mean) / std

    save_file({
        "train_images": torch.tensor(train_images),
        "train_labels": torch.tensor(train_labels, dtype=torch.long),
        "test_images": torch.tensor(test_images),
        "test_labels": torch.tensor(test_labels, dtype=torch.long),
    }, SAFETENSORS_PATH)

    import shutil
    shutil.rmtree("./data")
    print(f"Dataset saved to {SAFETENSORS_PATH}, removed data folder")

def get_mnist_data():
    if not os.path.exists(SAFETENSORS_PATH):
        build_safetensors()

    data = load_file(SAFETENSORS_PATH)
    return data["train_images"], data["train_labels"], data["test_images"], data["test_labels"]

if __name__ == "__main__":
    build_safetensors()
