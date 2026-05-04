import time

import numpy as np
import zyx
from safetensors import safe_open


def he_kaiming_init(rows, cols):
    limit = np.sqrt(6.0 / rows)
    return np.random.uniform(-limit, limit, (rows, cols)).astype(np.float32)


class SNN:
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
        self.T = T
        self.threshold = threshold
        self.alpha = float(np.exp(np.array(-1.0 / tau, dtype=np.float32)))
        self.oma = 1.0 - self.alpha

        self.W1 = zyx.Tensor(he_kaiming_init(input_size, hidden1))
        self.b1 = zyx.Tensor.zeros(hidden1, dtype=zyx.DType.F32)
        self.W2 = zyx.Tensor(he_kaiming_init(hidden1, hidden2))
        self.b2 = zyx.Tensor.zeros(hidden2, dtype=zyx.DType.F32)
        self.W3 = zyx.Tensor(he_kaiming_init(hidden2, num_classes))
        self.b3 = zyx.Tensor.zeros(num_classes, dtype=zyx.DType.F32)

        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        self.input_size = input_size
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.num_classes = num_classes

        self._one = zyx.Tensor(1.0, dtype=zyx.DType.F32)
        self._neg_one = zyx.Tensor(-1.0, dtype=zyx.DType.F32)
        self._sigma = zyx.Tensor(0.5, dtype=zyx.DType.F32)
        self._th_t = zyx.Tensor(self.threshold, dtype=zyx.DType.F32)
        self._alpha_t = zyx.Tensor(self.alpha, dtype=zyx.DType.F32)
        self._oma_t = zyx.Tensor(self.oma, dtype=zyx.DType.F32)
        self._T_t = zyx.Tensor(float(self.T), dtype=zyx.DType.F32)
        self._inv_T = self._one / self._T_t

    def get_params(self):
        return self.params

    def set_params(self, new_params):
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = new_params
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def forward_store(self, x):
        B = x.shape()[0]
        h1 = self.hidden1
        h2 = self.hidden2
        n_out = self.num_classes
        T = self.T
        th = self.threshold

        alpha_t = self._alpha_t
        oma_t = self._oma_t
        th_t = self._th_t

        v1 = zyx.Tensor.zeros(B, h1, dtype=zyx.DType.F32)
        v2 = zyx.Tensor.zeros(B, h2, dtype=zyx.DType.F32)
        sum_out = zyx.Tensor.zeros(B, n_out, dtype=zyx.DType.F32)

        cache_spikes1 = []
        cache_spikes2 = []
        cache_v1_pre = []
        cache_v2_pre = []

        for _ in range(T):
            v1_pre = alpha_t * v1 + oma_t * (x @ self.W1 + self.b1)
            spike1 = v1_pre.cmpgt(th_t).cast(zyx.DType.F32)
            v1 = v1_pre - spike1 * th_t

            v2_pre = alpha_t * v2 + oma_t * (spike1 @ self.W2 + self.b2)
            spike2 = v2_pre.cmpgt(th_t).cast(zyx.DType.F32)
            v2 = v2_pre - spike2 * th_t

            sum_out = sum_out + spike2 @ self.W3 + self.b3

            cache_spikes1.append(spike1)
            cache_spikes2.append(spike2)
            cache_v1_pre.append(v1_pre)
            cache_v2_pre.append(v2_pre)

        output = sum_out * self._inv_T
        return output, (cache_spikes1, cache_spikes2, cache_v1_pre, cache_v2_pre)

    def backward(self, x, target, output, stored):
        B = x.shape()[0]
        T = self.T

        cache_spikes1, cache_spikes2, cache_v1_pre, cache_v2_pre = stored

        B_t = zyx.Tensor(float(B), dtype=zyx.DType.F32)
        bs = self._one / B_t
        d_output = (output.softmax([-1]) - target.one_hot(10).cast(zyx.DType.F32)) * bs
        d_sum_out = d_output * self._inv_T

        dW1_acc = zyx.Tensor.zeros(self.input_size, self.hidden1, dtype=zyx.DType.F32)
        db1_acc = zyx.Tensor.zeros(self.hidden1, dtype=zyx.DType.F32)
        dW2_acc = zyx.Tensor.zeros(self.hidden1, self.hidden2, dtype=zyx.DType.F32)
        db2_acc = zyx.Tensor.zeros(self.hidden2, dtype=zyx.DType.F32)
        dW3_acc = zyx.Tensor.zeros(self.hidden2, self.num_classes, dtype=zyx.DType.F32)
        db3_acc = zyx.Tensor.zeros(self.num_classes, dtype=zyx.DType.F32)

        dv1 = zyx.Tensor.zeros(B, self.hidden1, dtype=zyx.DType.F32)
        dv2 = zyx.Tensor.zeros(B, self.hidden2, dtype=zyx.DType.F32)

        for t in reversed(range(T)):
            v2_pre = cache_v2_pre[t]

            dW3_t = cache_spikes2[t].t() @ d_sum_out
            db3_t = d_sum_out.sum(dim=0)
            d_spike2 = d_sum_out @ self.W3.t()

            dW3_acc = dW3_acc + dW3_t
            db3_acc = db3_acc + db3_t

            diff2 = v2_pre - self._th_t
            surr2 = self._sigma * (self._neg_one * self._sigma * diff2.abs()).exp()
            dv2_pre = d_spike2 * surr2 + dv2 * (self._one - self._th_t * surr2)

            d_pre2 = self._oma_t * dv2_pre
            dW2_acc = dW2_acc + cache_spikes1[t].t() @ d_pre2
            db2_acc = db2_acc + d_pre2.sum(dim=0)
            d_spike1 = d_pre2 @ self.W2.t()

            dv2 = dv2_pre * self._alpha_t

            v1_pre = cache_v1_pre[t]

            diff1 = v1_pre - self._th_t
            surr1 = self._sigma * (self._neg_one * self._sigma * diff1.abs()).exp()
            dv1_pre = d_spike1 * surr1 + dv1 * (self._one - self._th_t * surr1)

            d_pre1 = self._oma_t * dv1_pre
            dW1_acc = dW1_acc + x.t() @ d_pre1
            db1_acc = db1_acc + d_pre1.sum(dim=0)

            dv1 = dv1_pre * self._alpha_t

        return [dW1_acc, db1_acc, dW2_acc, db2_acc, dW3_acc, db3_acc]


def evaluate(model, test_x, test_y):
    zyx.Tensor.set_training(False)
    logits, _ = model.forward_store(test_x)
    pred = logits.argmax_axis(1)
    correct_f32 = pred.equal(test_y).cast(zyx.DType.F32)
    correct = correct_f32.sum().numpy().item()
    total = test_y.shape()[0]
    accuracy = 100.0 * correct / total
    print(f"\nOverall Test Accuracy: {accuracy:.2f}% ({int(correct)}/{total})")

    print(f"\nPer-class Accuracy:")
    pred_np = pred.numpy()
    y_np = test_y.numpy()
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
    print("Loading MNIST...")
    with safe_open("mnist.safetensors", framework="np") as f:
        train_images = f.get_tensor("train_images")
        train_labels = f.get_tensor("train_labels")
        test_images = f.get_tensor("test_images")
        test_labels = f.get_tensor("test_labels")

    train_x_np = train_images.reshape(60000, 784).astype(np.float32)
    train_y_np = train_labels.astype(np.int64)
    test_x_np = test_images.reshape(10000, 784).astype(np.float32)
    test_y_np = test_labels.astype(np.int64)

    np.random.seed(0)
    train_x = zyx.Tensor(train_x_np)
    train_y = zyx.Tensor(train_y_np)
    test_x = zyx.Tensor(test_x_np)
    test_y = zyx.Tensor(test_y_np)

    model = SNN(T=30)
    optimizer = zyx.Adam(learning_rate=3e-3)

    n_train = 60000
    batch_size = 128
    total_steps = 110
    warmup_steps = 10

    print(f"\nTraining SNN for {total_steps} steps (T=30 time steps)")
    print(f"Architecture: 784 -> 256 -> 128 -> 10\n")

    zyx.Tensor.realize_all()

    for step in range(total_steps):
        indices = np.random.randint(0, n_train, size=batch_size)
        indices_t = zyx.Tensor(indices)

        x = train_x.index_select(0, indices_t)
        y = train_y.index_select(0, indices_t)

        t0 = time.perf_counter()

        output, stored = model.forward_store(x)
        zyx.Tensor.realize_all()
        loss = output.cross_entropy(y.one_hot(10), [-1]).mean()
        pred = output.argmax_axis(1)
        correct_t = pred.equal(y).cast(zyx.DType.F32).sum()
        loss_val = loss.numpy().item()
        correct_val = correct_t.numpy().item()

        grads = model.backward(x, y, output, stored)
        optimizer.update(model, grads)

        zyx.Tensor.realize_all()

        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000

        if step >= warmup_steps:
            if (step - warmup_steps) % 10 == 0 or step == total_steps - 1:
                print(
                    f"Step {step + 1:4d} | Loss: {loss_val:.4f} | Acc: {100.0 * correct_val / batch_size:.1f}% | Time: {elapsed_ms:.2f} ms"
                )


if __name__ == "__main__":
    train()
