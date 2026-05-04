import numpy as np
import torch
import zyx

np.random.seed(42)

input_size, hidden1, hidden2, num_classes, T = 784, 256, 128, 10, 30
tau, threshold = 100.0, 1.0
B = 128

W1_np = np.random.uniform(-np.sqrt(6.0/input_size), np.sqrt(6.0/input_size), (input_size, hidden1)).astype(np.float32)
W2_np = np.random.uniform(-np.sqrt(6.0/hidden1), np.sqrt(6.0/hidden1), (hidden1, hidden2)).astype(np.float32)
W3_np = np.random.uniform(-np.sqrt(6.0/hidden2), np.sqrt(6.0/hidden2), (hidden2, num_classes)).astype(np.float32)
x_np = np.random.randn(B, input_size).astype(np.float32)
y_np = np.random.randint(0, num_classes, size=B).astype(np.int64)

alpha = float(np.exp(np.array(-1.0 / tau, dtype=np.float32)))
oma = 1.0 - alpha

# === ZYX ===
W1_z = zyx.Tensor(W1_np.copy())
b1_z = zyx.Tensor.zeros(hidden1, dtype=zyx.DType.F32)
W2_z = zyx.Tensor(W2_np.copy())
b2_z = zyx.Tensor.zeros(hidden2, dtype=zyx.DType.F32)
W3_z = zyx.Tensor(W3_np.copy())
b3_z = zyx.Tensor.zeros(num_classes, dtype=zyx.DType.F32)
x_z = zyx.Tensor(x_np.copy())
y_z = zyx.Tensor(y_np.copy())

one_z = zyx.Tensor(1.0, dtype=zyx.DType.F32)
neg_one_z = zyx.Tensor(-1.0, dtype=zyx.DType.F32)
sigma_z = zyx.Tensor(0.5, dtype=zyx.DType.F32)
th_t_z = zyx.Tensor(threshold, dtype=zyx.DType.F32)
alpha_t_z = zyx.Tensor(alpha, dtype=zyx.DType.F32)
oma_t_z = zyx.Tensor(oma, dtype=zyx.DType.F32)
T_t_z = zyx.Tensor(float(T), dtype=zyx.DType.F32)
inv_T_z = one_z / T_t_z
B_t_z = zyx.Tensor(float(B), dtype=zyx.DType.F32)

v1_z = zyx.Tensor.zeros(B, hidden1, dtype=zyx.DType.F32)
v2_z = zyx.Tensor.zeros(B, hidden2, dtype=zyx.DType.F32)
sum_out_z = zyx.Tensor.zeros(B, num_classes, dtype=zyx.DType.F32)
cache_spikes1_z, cache_spikes2_z, cache_v1_pre_z, cache_v2_pre_z = [], [], [], []

for t in range(T):
    v1_pre_z = alpha_t_z * v1_z + oma_t_z * (x_z @ W1_z + b1_z)
    spike1_z = v1_pre_z.cmpgt(th_t_z).cast(zyx.DType.F32)
    v1_z = v1_pre_z - spike1_z * th_t_z
    v2_pre_z = alpha_t_z * v2_z + oma_t_z * (spike1_z @ W2_z + b2_z)
    spike2_z = v2_pre_z.cmpgt(th_t_z).cast(zyx.DType.F32)
    v2_z = v2_pre_z - spike2_z * th_t_z
    sum_out_z = sum_out_z + spike2_z @ W3_z + b3_z
    cache_spikes1_z.append(spike1_z)
    cache_spikes2_z.append(spike2_z)
    cache_v1_pre_z.append(v1_pre_z)
    cache_v2_pre_z.append(v2_pre_z)

output_z = sum_out_z * inv_T_z
zyx.Tensor.realize_all()
loss_z = output_z.cross_entropy(y_z.one_hot(num_classes), [-1]).mean()
zyx.Tensor.realize_all()
print(f"Zyx loss: {loss_z.numpy().item():.6f}")

bs_z = one_z / B_t_z
d_output_z = (output_z.softmax([-1]) - y_z.one_hot(num_classes).cast(zyx.DType.F32)) * bs_z
d_sum_out_z = d_output_z * inv_T_z

dW1_acc_z = zyx.Tensor.zeros(input_size, hidden1, dtype=zyx.DType.F32)
db1_acc_z = zyx.Tensor.zeros(hidden1, dtype=zyx.DType.F32)
dW2_acc_z = zyx.Tensor.zeros(hidden1, hidden2, dtype=zyx.DType.F32)
db2_acc_z = zyx.Tensor.zeros(hidden2, dtype=zyx.DType.F32)
dW3_acc_z = zyx.Tensor.zeros(hidden2, num_classes, dtype=zyx.DType.F32)
db3_acc_z = zyx.Tensor.zeros(num_classes, dtype=zyx.DType.F32)
dv1_z = zyx.Tensor.zeros(B, hidden1, dtype=zyx.DType.F32)
dv2_z = zyx.Tensor.zeros(B, hidden2, dtype=zyx.DType.F32)

for t in reversed(range(T)):
    v2_pre = cache_v2_pre_z[t]
    dW3_t = cache_spikes2_z[t].t() @ d_sum_out_z
    db3_t = d_sum_out_z.sum(dim=0)
    d_spike2 = d_sum_out_z @ W3_z.t()
    dW3_acc_z = dW3_acc_z + dW3_t
    db3_acc_z = db3_acc_z + db3_t
    diff2 = v2_pre - th_t_z
    surr2 = sigma_z * (neg_one_z * sigma_z * diff2.abs()).exp()
    dv2_pre = d_spike2 * surr2 + dv2_z * (one_z - th_t_z * surr2)
    d_pre2 = oma_t_z * dv2_pre
    dW2_acc_z = dW2_acc_z + cache_spikes1_z[t].t() @ d_pre2
    db2_acc_z = db2_acc_z + d_pre2.sum(dim=0)
    d_spike1 = d_pre2 @ W2_z.t()
    dv2_z = dv2_pre * alpha_t_z
    v1_pre = cache_v1_pre_z[t]
    diff1 = v1_pre - th_t_z
    surr1 = sigma_z * (neg_one_z * sigma_z * diff1.abs()).exp()
    dv1_pre = d_spike1 * surr1 + dv1_z * (one_z - th_t_z * surr1)
    d_pre1 = oma_t_z * dv1_pre
    dW1_acc_z = dW1_acc_z + x_z.t() @ d_pre1
    db1_acc_z = db1_acc_z + d_pre1.sum(dim=0)
    dv1_z = dv1_pre * alpha_t_z

zyx.Tensor.realize_all()

# === TORCH ===
W1_t = torch.tensor(W1_np.copy())
b1_t = torch.zeros(hidden1)
W2_t = torch.tensor(W2_np.copy())
b2_t = torch.zeros(hidden2)
W3_t = torch.tensor(W3_np.copy())
b3_t = torch.zeros(num_classes)
x_t = torch.tensor(x_np.copy())
y_t = torch.tensor(y_np.copy())

v1_t = torch.zeros(B, hidden1)
v2_t = torch.zeros(B, hidden2)
sum_out_t = torch.zeros(B, num_classes)
cache_spikes1_t, cache_spikes2_t, cache_v1_pre_t, cache_v2_pre_t = [], [], [], []

for t in range(T):
    v1_pre_t = alpha * v1_t + oma * (x_t @ W1_t + b1_t)
    spike1_t = (v1_pre_t > threshold).float()
    v1_t = v1_pre_t - spike1_t * threshold
    v2_pre_t = alpha * v2_t + oma * (spike1_t @ W2_t + b2_t)
    spike2_t = (v2_pre_t > threshold).float()
    v2_t = v2_pre_t - spike2_t * threshold
    sum_out_t = sum_out_t + spike2_t @ W3_t + b3_t
    cache_spikes1_t.append(spike1_t)
    cache_spikes2_t.append(spike2_t)
    cache_v1_pre_t.append(v1_pre_t)
    cache_v2_pre_t.append(v2_pre_t)

output_t = sum_out_t / T
loss_t = torch.nn.functional.cross_entropy(output_t, y_t)
print(f"Torch loss: {loss_t.item():.6f}")

probs_t = torch.softmax(output_t, dim=-1)
one_hot_t = torch.nn.functional.one_hot(y_t, num_classes).float()
d_output_t = (probs_t - one_hot_t) / B
d_sum_out_t = d_output_t / T

dW1_acc_t = torch.zeros_like(W1_t)
db1_acc_t = torch.zeros_like(b1_t)
dW2_acc_t = torch.zeros_like(W2_t)
db2_acc_t = torch.zeros_like(b2_t)
dW3_acc_t = torch.zeros_like(W3_t)
db3_acc_t = torch.zeros_like(b3_t)
dv1_t = torch.zeros(B, hidden1)
dv2_t = torch.zeros(B, hidden2)

for t in reversed(range(T)):
    v2_pre = cache_v2_pre_t[t]
    dW3_t = cache_spikes2_t[t].t() @ d_sum_out_t
    db3_t = d_sum_out_t.sum(dim=0)
    d_spike2 = d_sum_out_t @ W3_t.t()
    dW3_acc_t = dW3_acc_t + dW3_t
    db3_acc_t = db3_acc_t + db3_t
    diff2 = v2_pre - threshold
    surr2 = 0.5 * torch.exp(-0.5 * diff2.abs())
    dv2_pre = d_spike2 * surr2 + dv2_t * (1.0 - threshold * surr2)
    d_pre2 = oma * dv2_pre
    dW2_acc_t = dW2_acc_t + cache_spikes1_t[t].t() @ d_pre2
    db2_acc_t = db2_acc_t + d_pre2.sum(dim=0)
    d_spike1 = d_pre2 @ W2_t.t()
    dv2_t = dv2_pre * alpha
    v1_pre = cache_v1_pre_t[t]
    diff1 = v1_pre - threshold
    surr1 = 0.5 * torch.exp(-0.5 * diff1.abs())
    dv1_pre = d_spike1 * surr1 + dv1_t * (1.0 - threshold * surr1)
    d_pre1 = oma * dv1_pre
    dW1_acc_t = dW1_acc_t + x_t.t() @ d_pre1
    db1_acc_t = db1_acc_t + d_pre1.sum(dim=0)
    dv1_t = dv1_pre * alpha

print(f"\n=== Output comparison ===")
print(f"Max output diff: {np.max(np.abs(output_z.numpy() - output_t.numpy())):.2e}")

print(f"\n=== Gradient comparison ===")
for name, gz, gt in [("dW1", dW1_acc_z.numpy(), dW1_acc_t.numpy()),
                      ("db1", db1_acc_z.numpy(), db1_acc_t.numpy()),
                      ("dW2", dW2_acc_z.numpy(), dW2_acc_t.numpy()),
                      ("db2", db2_acc_z.numpy(), db2_acc_t.numpy()),
                      ("dW3", dW3_acc_z.numpy(), dW3_acc_t.numpy()),
                      ("db3", db3_acc_z.numpy(), db3_acc_t.numpy())]:
    print(f"{name} diff: {np.max(np.abs(gz - gt)):.2e}")
