import numpy as np
import torch
import zyx

def he_kaiming_init(rows, cols):
    limit = np.sqrt(6.0 / rows)
    return np.random.uniform(-limit, limit, (rows, cols)).astype(np.float32)

np.random.seed(42)
torch.manual_seed(42)

input_size, hidden1, hidden2, num_classes, T = 784, 256, 128, 10, 30
tau, threshold = 100.0, 1.0
B = 128

alpha = float(np.exp(np.array(-1.0 / tau, dtype=np.float32)))
oma = 1.0 - alpha

# Same weights for both
W1_np = he_kaiming_init(input_size, hidden1)
b1_np = np.zeros(hidden1, dtype=np.float32)
W2_np = he_kaiming_init(hidden1, hidden2)
b2_np = np.zeros(hidden2, dtype=np.float32)
W3_np = he_kaiming_init(hidden2, num_classes)
b3_np = np.zeros(num_classes, dtype=np.float32)

x_np = np.random.randn(B, input_size).astype(np.float32)

# === ZYX ===
print("=== ZYX Forward ===")
W1_z = zyx.Tensor(W1_np)
b1_z = zyx.Tensor.zeros(hidden1, dtype=zyx.DType.F32)
W2_z = zyx.Tensor(W2_np)
b2_z = zyx.Tensor.zeros(hidden2, dtype=zyx.DType.F32)
W3_z = zyx.Tensor(W3_np)
b3_z = zyx.Tensor.zeros(num_classes, dtype=zyx.DType.F32)
x_z = zyx.Tensor(x_np)

one_z = zyx.Tensor(1.0, dtype=zyx.DType.F32)
neg_one_z = zyx.Tensor(-1.0, dtype=zyx.DType.F32)
sigma_z = zyx.Tensor(0.5, dtype=zyx.DType.F32)
th_t_z = zyx.Tensor(threshold, dtype=zyx.DType.F32)
alpha_t_z = zyx.Tensor(alpha, dtype=zyx.DType.F32)
oma_t_z = zyx.Tensor(oma, dtype=zyx.DType.F32)

print(f"one_z shape: {one_z.shape()}")
print(f"alpha_t shape: {alpha_t_z.shape()}")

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

output_z = sum_out_z * (one_z / zyx.Tensor(float(T), dtype=zyx.DType.F32))
output_z_np = output_z.numpy()

print(f"v1_pre[0, :5] = {cache_v1_pre_z[0].numpy()[0, :5]}")
print(f"spike1[0, :5] = {cache_spikes1_z[0].numpy()[0, :5]}")
print(f"output_z[:3, :3] =\n{output_z_np[:3, :3]}")

# === TORCH ===
print("\n=== Torch Forward ===")
W1_t = torch.tensor(W1_np)
b1_t = torch.zeros(hidden1)
W2_t = torch.tensor(W2_np)
b2_t = torch.zeros(hidden2)
W3_t = torch.tensor(W3_np)
b3_t = torch.zeros(num_classes)
x_t = torch.tensor(x_np)

th_t_th = torch.tensor(threshold)
one_t_th = torch.tensor(1.0)

v1_t = torch.zeros(B, hidden1)
v2_t = torch.zeros(B, hidden2)
sum_out_t = torch.zeros(B, num_classes)

cache_spikes1_t, cache_spikes2_t, cache_v1_pre_t, cache_v2_pre_t = [], [], [], []

for t in range(T):
    v1_pre_t = alpha * v1_t + oma * (x_t @ W1_t + b1_t)
    spike1_t = (v1_pre_t > threshold).float()
    v1_t = v1_pre_t - spike1_t * th_t_th

    v2_pre_t = alpha * v2_t + oma * (spike1_t @ W2_t + b2_t)
    spike2_t = (v2_pre_t > threshold).float()
    v2_t = v2_pre_t - spike2_t * th_t_th

    sum_out_t = sum_out_t + spike2_t @ W3_t + b3_t

    cache_spikes1_t.append(spike1_t)
    cache_spikes2_t.append(spike2_t)
    cache_v1_pre_t.append(v1_pre_t)
    cache_v2_pre_t.append(v2_pre_t)

output_t = sum_out_t / T
output_t_np = output_t.numpy()

print(f"v1_pre[0, :5] = {cache_v1_pre_t[0][0, :5].numpy()}")
print(f"spike1[0, :5] = {cache_spikes1_t[0][0, :5].numpy()}")
print(f"output_t[:3, :3] =\n{output_t_np[:3, :3]}")

print(f"\n=== Comparison ===")
print(f"Max output diff: {np.max(np.abs(output_z_np - output_t_np))}")
print(f"Max v1_pre diff: {np.max(np.abs(cache_v1_pre_z[0].numpy() - cache_v1_pre_t[0].numpy()))}")

# Check shapes of scalar tensors
print(f"\n=== Shape checks ===")
print(f"one_z.shape: {one_z.shape()}")
print(f"alpha_t_z.shape: {alpha_t_z.shape()}")
print(f"neg_one_z.shape: {neg_one_z.shape()}")
print(f"sigma_z.shape: {sigma_z.shape()}")
print(f"th_t_z.shape: {th_t_z.shape()}")

# Test broadcasting
test_a = zyx.Tensor.ones(3, 5, dtype=zyx.DType.F32)
test_b = zyx.Tensor(2.0, dtype=zyx.DType.F32)
print(f"\ntest_a shape: {test_a.shape()}")
print(f"test_b shape: {test_b.shape()}")
test_c = test_a * test_b
print(f"(test_a * test_b).shape: {test_c.shape()}")
print(f"(test_a * test_b).numpy():\n{test_c.numpy()}")
