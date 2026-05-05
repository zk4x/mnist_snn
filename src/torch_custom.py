import time
import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open


def he_kaiming_init(rows, cols):
    limit = np.sqrt(6.0 / rows)
    return torch.tensor(
        np.random.uniform(-limit, limit, (rows, cols)).astype(np.float32)
    )


class SNN(nn.Module):
    def __init__(
        self,
        input_size=784,
        hidden1=256,
        hidden2=128,
        num_classes=10,
        T=30,
        tau=100.0,
        threshold=1.0,
    ):
        super().__init__()
        self.T = T
        self.threshold = threshold
        self.alpha = float(torch.exp(torch.tensor(-1.0 / tau)))
        self.oma = 1.0 - self.alpha
        self.sigma = 0.5

        self.W1 = nn.Parameter(he_kaiming_init(input_size, hidden1))
        self.b1 = nn.Parameter(torch.zeros(hidden1))
        self.W2 = nn.Parameter(he_kaiming_init(hidden1, hidden2))
        self.b2 = nn.Parameter(torch.zeros(hidden2))
        self.W3 = nn.Parameter(he_kaiming_init(hidden2, num_classes))
        self.b3 = nn.Parameter(torch.zeros(num_classes))

        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        self.input_size = input_size
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.num_classes = num_classes

    def get_params(self):
        return self.params

    def forward_store(self, x):
        B = x.shape[0]
        h1 = self.hidden1
        h2 = self.hidden2
        n_out = self.num_classes
        T = self.T
        th = self.threshold

        device = x.device
        v1 = torch.zeros(B, h1, device=device)
        v2 = torch.zeros(B, h2, device=device)
        sum_out = torch.zeros(B, n_out, device=device)

        cache_spikes1 = []
        cache_spikes2 = []
        cache_v1_pre = []
        cache_v2_pre = []

        for _ in range(T):
            v1_pre = self.alpha * v1 + self.oma * (x @ self.W1 + self.b1)
            spike1 = (v1_pre > th).float()
            v1 = v1_pre - spike1 * th

            v2_pre = self.alpha * v2 + self.oma * (spike1 @ self.W2 + self.b2)
            spike2 = (v2_pre > th).float()
            v2 = v2_pre - spike2 * th

            sum_out = sum_out + spike2 @ self.W3 + self.b3

            cache_spikes1.append(spike1)
            cache_spikes2.append(spike2)
            cache_v1_pre.append(v1_pre)
            cache_v2_pre.append(v2_pre)

        output = sum_out / T
        return output, (cache_spikes1, cache_spikes2, cache_v1_pre, cache_v2_pre)

    def backward(self, x, target, stored):
        B = x.shape[0]
        T = self.T
        sigma = self.sigma

        cache_spikes1, cache_spikes2, cache_v1_pre, cache_v2_pre = stored

        # Compute output again from stored spikes
        output = self._reconstruct_output(stored)

        # d_loss/d_output for cross-entropy + softmax
        probs = torch.softmax(output, dim=-1)
        one_hot = torch.nn.functional.one_hot(target, self.num_classes).float()
        d_output = (probs - one_hot) / B  # already averaged
        d_sum_out = d_output / T

        dW1_acc = torch.zeros_like(self.W1)
        db1_acc = torch.zeros_like(self.b1)
        dW2_acc = torch.zeros_like(self.W2)
        db2_acc = torch.zeros_like(self.b2)
        dW3_acc = torch.zeros_like(self.W3)
        db3_acc = torch.zeros_like(self.b3)

        one_t = torch.tensor(1.0, device=x.device)
        th_t = torch.tensor(self.threshold, device=x.device)

        dv1 = torch.zeros(B, self.hidden1, device=x.device)
        dv2 = torch.zeros(B, self.hidden2, device=x.device)

        for t in reversed(range(T)):
            v2_pre = cache_v2_pre[t]

            dW3_t = cache_spikes2[t].t() @ d_sum_out
            db3_t = d_sum_out.sum(dim=0)
            d_spike2 = d_sum_out @ self.W3.t()

            dW3_acc = dW3_acc + dW3_t
            db3_acc = db3_acc + db3_t

            diff2 = v2_pre - self.threshold
            surr2 = sigma * torch.exp(-sigma * diff2.abs())
            dv2_pre = d_spike2 * surr2 + dv2 * (one_t - th_t * surr2)

            d_pre2 = self.oma * dv2_pre
            dW2_acc = dW2_acc + cache_spikes1[t].t() @ d_pre2
            db2_acc = db2_acc + d_pre2.sum(dim=0)
            d_spike1 = d_pre2 @ self.W2.t()

            dv2 = dv2_pre * self.alpha

            v1_pre = cache_v1_pre[t]

            diff1 = v1_pre - self.threshold
            surr1 = sigma * torch.exp(-sigma * diff1.abs())
            dv1_pre = d_spike1 * surr1 + dv1 * (one_t - th_t * surr1)

            d_pre1 = self.oma * dv1_pre
            dW1_acc = dW1_acc + x.t() @ d_pre1
            db1_acc = db1_acc + d_pre1.sum(dim=0)

            dv1 = dv1_pre * self.alpha

        return [dW1_acc, db1_acc, dW2_acc, db2_acc, dW3_acc, db3_acc]

    def _reconstruct_output(self, stored):
        cache_spikes2 = stored[1]
        T = self.T
        device = cache_spikes2[0].device
        sum_out = torch.zeros(
            cache_spikes2[0].shape[0], self.num_classes, device=device
        )
        for t in range(T):
            sum_out = sum_out + cache_spikes2[t] @ self.W3 + self.b3
        return sum_out / T


def evaluate(model, test_x, test_y, device):
    with torch.no_grad():
        output, _ = model.forward_store(test_x)
        pred = output.argmax(dim=1)
        correct = (pred == test_y).sum().item()
        total = test_y.shape[0]
        accuracy = 100.0 * correct / total
        print(f"\nOverall Test Accuracy: {accuracy:.2f}% ({correct}/{total})")

        print(f"\nPer-class Accuracy:")
        pred_np = pred.cpu().numpy()
        y_np = test_y.cpu().numpy()
        for i in range(10):
            mask = y_np == i
            class_total = mask.sum()
            if class_total > 0:
                class_correct = (pred_np[mask] == y_np[mask]).sum()
                print(
                    f"  Digit {i}: {100.0 * class_correct / class_total:.2f}% ({int(class_correct)}/{int(class_total)})"
                )

    return accuracy


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} (custom backward)")

    print("Loading MNIST...")
    with safe_open("mnist.safetensors", framework="np") as f:
        train_images = f.get_tensor("train_images")
        train_labels = f.get_tensor("train_labels")
        test_images = f.get_tensor("test_images")
        test_labels = f.get_tensor("test_labels")

    train_x = torch.tensor(train_images).view(-1, 784).to(device)
    train_y = torch.tensor(train_labels).to(device)
    test_x = torch.tensor(test_images).view(-1, 784).to(device)
    test_y = torch.tensor(test_labels).to(device)

    np.random.seed(0)
    model = SNN(T=30).to(device)
    #model.compile()
    lr = 3e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_train = 60000
    batch_size = 128
    total_steps = 110
    warmup_steps = 10

    print(f"\nTraining SNN for {total_steps} steps (T=30 time steps)")
    print(f"Architecture: 784 -> 256 -> 128 -> 10\n")

    for step in range(total_steps):
        indices = np.random.randint(0, n_train, size=batch_size)
        indices_t = torch.tensor(indices, dtype=torch.long, device=device)
        x = train_x[indices_t]
        y = train_y[indices_t]

        t0 = time.perf_counter()

        output, stored = model.forward_store(x)
        loss = torch.nn.functional.cross_entropy(output, y)
        pred = output.argmax(dim=1)
        correct_t = (pred == y).sum()

        grads = model.backward(x, y, stored)
        optimizer.zero_grad()
        for p, g in zip(model.parameters(), grads):
            p.grad = g
        optimizer.step()

        loss_val = loss.item()
        correct_val = correct_t.item()

        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000

        if step >= warmup_steps:
            if (step - warmup_steps) % 10 == 0 or step == total_steps - 1:
                print(
                    f"Step {step + 1:4d} | Loss: {loss_val:.4f} | Acc: {100.0 * correct_val / batch_size:.1f}% | Time: {elapsed_ms:.2f} ms"
                )


if __name__ == "__main__":
    train()
