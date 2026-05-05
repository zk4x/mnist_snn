import time
import torch
import torch.nn as nn
import torch.optim as optim
from safetensors.torch import load_file
from torch.utils.data import DataLoader, TensorDataset
from safetensors import safe_open


class SpikeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold=1.0):
        ctx.save_for_backward(x)
        ctx.threshold = threshold
        return (x >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        threshold = ctx.threshold
        sigma = 0.5
        return grad_output * sigma * torch.exp(-sigma * (x - threshold).abs()), None


class LIFNeuron(nn.Module):
    def __init__(self, tau=100.0, threshold=1.0, dt=1.0):
        super().__init__()
        self.tau = tau
        self.threshold = threshold
        self.dt = dt
        self.register_buffer("alpha", torch.exp(torch.tensor(-dt / tau)))

    def forward(self, x, v):
        v = self.alpha * v + (1 - self.alpha) * x
        spikes = SpikeFunction.apply(v, self.threshold)
        v = v - spikes * self.threshold
        return v, spikes


class SNN(nn.Module):
    def __init__(self, input_size=784, hidden1=256, hidden2=128, num_classes=10, T=30):
        super().__init__()
        self.T = T
        self.fc1 = nn.Linear(input_size, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)
        self.lif1 = LIFNeuron(tau=100.0)
        self.lif2 = LIFNeuron(tau=100.0)

    def forward(self, x):
        batch_size = x.size(0)
        v1 = torch.zeros(batch_size, self.fc1.out_features, device=x.device)
        v2 = torch.zeros(batch_size, self.fc2.out_features, device=x.device)
        sum_output = torch.zeros(batch_size, self.fc3.out_features, device=x.device)

        for t in range(self.T):
            x1 = self.fc1(x)
            v1, s1 = self.lif1(x1, v1)

            x2 = self.fc2(s1)
            v2, s2 = self.lif2(x2, v2)

            sum_output = sum_output + self.fc3(s2)

        return sum_output / self.T


def evaluate(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            for i in range(target.size(0)):
                label = target[i].item()
                class_correct[label] += predicted[i].item() == label
                class_total[label] += 1

    accuracy = 100.0 * correct / total
    print(f"\nOverall Test Accuracy: {accuracy:.2f}% ({correct}/{total})")
    print(f"\nPer-class Accuracy:")
    for i in range(10):
        if class_total[i] > 0:
            print(
                f"  Digit {i}: {100.0 * class_correct[i] / class_total[i]:.2f}% ({class_correct[i]}/{class_total[i]})"
            )

    return accuracy


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading MNIST...")
    with safe_open("mnist.safetensors", framework="np") as f:
        train_images = f.get_tensor("train_images")
        train_labels = f.get_tensor("train_labels")
        test_images = f.get_tensor("test_images")
        test_labels = f.get_tensor("test_labels")

    train_x = torch.tensor(train_images).view(-1, 784)
    train_y = torch.tensor(train_labels)
    test_x = torch.tensor(test_images).view(-1, 784)
    test_y = torch.tensor(test_labels)

    train_set = TensorDataset(train_x, train_y)
    test_set = TensorDataset(test_x, test_y)
    train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

    model = SNN(T=30).to(device)
    #model.compile()
    optimizer = optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    print(f"\nTraining SNN for 10 epochs (T=30 time steps)")
    print(f"Architecture: 784 -> 256 -> 128 -> 10\n")

    total_train_steps = 0
    total_train_time = 0.0

    for epoch in range(10):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()

            step_start = time.perf_counter()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            step_end = time.perf_counter()

            total_train_time += step_end - step_start
            total_train_steps += 1

            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        train_acc = 100.0 * correct / total
        print(
            f"Epoch {epoch + 1:2d}/10 | Loss: {running_loss / len(train_loader):.4f} | Train Acc: {train_acc:.2f}%"
        )

    evaluate(model, test_loader, device)

    avg_train_time = total_train_time / total_train_steps * 1000
    print(f"\nAverage training step time: {avg_train_time:.2f} ms")

    model.eval()
    total_infer_time = 0.0
    total_infer_steps = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)

            step_start = time.perf_counter()
            output = model(data)
            step_end = time.perf_counter()

            total_infer_time += step_end - step_start
            total_infer_steps += 1

    avg_infer_time = total_infer_time / total_infer_steps * 1000
    print(f"Average inference step time: {avg_infer_time:.2f} ms")


if __name__ == "__main__":
    train()
