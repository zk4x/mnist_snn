import numpy as np
import torch
import zyx

np.random.seed(0)

input_size, hidden1, hidden2, num_classes, T = 784, 256, 128, 10, 30
tau, threshold = 100.0, 1.0
B = 128
n_train = 60000

from safetensors import safe_open
with safe_open("mnist.safetensors", framework="np") as f:
    train_images_np = f.get_tensor("train_images").reshape(60000, 784).astype(np.float32)
    train_labels_np = f.get_tensor("train_labels").astype(np.int64)

# Same weights
W1_np = np.random.uniform(-np.sqrt(6.0/input_size), np.sqrt(6.0/input_size), (input_size, hidden1)).astype(np.float32)
W2_np = np.random.uniform(-np.sqrt(6.0/hidden1), np.sqrt(6.0/hidden1), (hidden1, hidden2)).astype(np.float32)
W3_np = np.random.uniform(-np.sqrt(6.0/hidden2), np.sqrt(6.0/hidden2), (hidden2, num_classes)).astype(np.float32)

alpha = float(np.exp(np.array(-1.0 / tau, dtype=np.float32)))
oma = 1.0 - alpha

# === ZYX ===
W1_z = zyx.Tensor(W1_np.copy()); b1_z = zyx.Tensor.zeros(hidden1, dtype=zyx.DType.F32)
W2_z = zyx.Tensor(W2_np.copy()); b2_z = zyx.Tensor.zeros(hidden2, dtype=zyx.DType.F32)
W3_z = zyx.Tensor(W3_np.copy()); b3_z = zyx.Tensor.zeros(num_classes, dtype=zyx.DType.F32)
train_x_z = zyx.Tensor(train_images_np.copy()); train_y_z = zyx.Tensor(train_labels_np.copy())

one_z = zyx.Tensor(1.0, dtype=zyx.DType.F32)
neg_one_z = zyx.Tensor(-1.0, dtype=zyx.DType.F32)
sigma_z = zyx.Tensor(0.5, dtype=zyx.DType.F32)
th_t_z = zyx.Tensor(threshold, dtype=zyx.DType.F32)
alpha_t_z = zyx.Tensor(alpha, dtype=zyx.DType.F32)
oma_t_z = zyx.Tensor(oma, dtype=zyx.DType.F32)
T_t_z = zyx.Tensor(float(T), dtype=zyx.DType.F32)
inv_T_z = one_z / T_t_z

class ZyxModel:
    def __init__(self):
        self.W1 = W1_z; self.b1 = b1_z; self.W2 = W2_z; self.b2 = b2_z; self.W3 = W3_z; self.b3 = b3_z
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        self.hidden1 = hidden1; self.hidden2 = hidden2; self.input_size = input_size; self.num_classes = num_classes; self.T = T; self.threshold = threshold; self.alpha = alpha; self.oma = oma
        self._one = one_z; self._neg_one = neg_one_z; self._sigma = sigma_z; self._th_t = th_t_z; self._alpha_t = alpha_t_z; self._oma_t = oma_t_z; self._T_t = T_t_z; self._inv_T = inv_T_z
    def get_params(self): return self.params
    def set_params(self, p): self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = p; self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
    def forward_store(self, x):
        B = x.shape()[0]
        v1 = zyx.Tensor.zeros(B, self.hidden1, dtype=zyx.DType.F32)
        v2 = zyx.Tensor.zeros(B, self.hidden2, dtype=zyx.DType.F32)
        sum_out = zyx.Tensor.zeros(B, self.num_classes, dtype=zyx.DType.F32)
        cs1, cs2, cv1, cv2 = [], [], [], []
        for _ in range(self.T):
            v1_pre = self._alpha_t * v1 + self._oma_t * (x @ self.W1 + self.b1)
            s1 = v1_pre.cmpgt(self._th_t).cast(zyx.DType.F32); v1 = v1_pre - s1 * self._th_t
            v2_pre = self._alpha_t * v2 + self._oma_t * (s1 @ self.W2 + self.b2)
            s2 = v2_pre.cmpgt(self._th_t).cast(zyx.DType.F32); v2 = v2_pre - s2 * self._th_t
            sum_out = sum_out + s2 @ self.W3 + self.b3
            cs1.append(s1); cs2.append(s2); cv1.append(v1_pre); cv2.append(v2_pre)
        output = sum_out * self._inv_T
        return output, (cs1, cs2, cv1, cv2)
    def backward(self, x, target, output, stored):
        B = x.shape()[0]
        cs1, cs2, cv1, cv2 = stored
        B_t = zyx.Tensor(float(B), dtype=zyx.DType.F32)
        bs = self._one / B_t
        d_out = (output.softmax([-1]) - target.one_hot(self.num_classes).cast(zyx.DType.F32)) * bs
        d_sum = d_out * self._inv_T
        dW3 = zyx.Tensor.zeros(self.hidden2, self.num_classes, dtype=zyx.DType.F32)
        db3 = zyx.Tensor.zeros(self.num_classes, dtype=zyx.DType.F32)
        dv2 = zyx.Tensor.zeros(B, self.hidden2, dtype=zyx.DType.F32)
        for t in reversed(range(self.T)):
            dW3_t = cs2[t].t() @ d_sum; db3_t = d_sum.sum(dim=0); ds2 = d_sum @ self.W3.t()
            dW3 = dW3 + dW3_t; db3 = db3 + db3_t
            diff = cv2[t] - self._th_t; surr = self._sigma * (self._neg_one * self._sigma * diff.abs()).exp()
            dv2_pre = ds2 * surr + dv2 * (self._one - self._th_t * surr)
            dp2 = self._oma_t * dv2_pre; dW2 = zyx.Tensor.zeros(self.hidden1, self.hidden2, dtype=zyx.DType.F32)
            db2 = zyx.Tensor.zeros(self.hidden2, dtype=zyx.DType.F32)
            dW2 = dW2 + cs1[t].t() @ dp2; db2 = db2 + dp2.sum(dim=0); ds1 = dp2 @ self.W2.t()
            dv2 = dv2_pre * self._alpha_t
            diff1 = cv1[t] - self._th_t; surr1 = self._sigma * (self._neg_one * self._sigma * diff1.abs()).exp()
            dv1_pre = ds1 * surr1 + zyx.Tensor.zeros(B, self.hidden1, dtype=zyx.DType.F32) * (self._one - self._th_t * surr1)
            dp1 = self._oma_t * dv1_pre; dW1 = zyx.Tensor.zeros(self.input_size, self.hidden1, dtype=zyx.DType.F32)
            db1 = zyx.Tensor.zeros(self.hidden1, dtype=zyx.DType.F32)
            dW1 = dW1 + x.t() @ dp1; db1 = db1 + dp1.sum(dim=0)
        return [dW1, db1, dW2, db2, dW3, db3]

model_z = ZyxModel()
opt_z = zyx.Adam(learning_rate=3e-3)

# === TORCH ===
W1_t = torch.tensor(W1_np.copy()); b1_t = torch.zeros(hidden1)
W2_t = torch.tensor(W2_np.copy()); b2_t = torch.zeros(hidden2)
W3_t = torch.tensor(W3_np.copy()); b3_t = torch.zeros(num_classes)
train_x_t = torch.tensor(train_images_np.copy()); train_y_t = torch.tensor(train_labels_np.copy())

def torch_forward(x):
    B = x.shape[0]
    v1 = torch.zeros(B, hidden1); v2 = torch.zeros(B, hidden2)
    sum_out = torch.zeros(B, num_classes); cs1, cs2, cv1, cv2 = [], [], [], []
    for _ in range(T):
        v1_pre = alpha * v1 + oma * (x @ W1_t + b1_t)
        s1 = (v1_pre > threshold).float(); v1 = v1_pre - s1 * threshold
        v2_pre = alpha * v2 + oma * (s1 @ W2_t + b2_t)
        s2 = (v2_pre > threshold).float(); v2 = v2_pre - s2 * threshold
        sum_out = sum_out + s2 @ W3_t + b3_t
        cs1.append(s1); cs2.append(s2); cv1.append(v1_pre); cv2.append(v2_pre)
    return sum_out / T, (cs1, cs2, cv1, cv2)

def torch_backward(x, target, output, stored):
    B = x.shape[0]
    cs1, cs2, cv1, cv2 = stored
    probs = torch.softmax(output, dim=-1)
    one_hot = torch.nn.functional.one_hot(target, num_classes).float()
    d_out = (probs - one_hot) / B; d_sum = d_out / T
    dW3 = torch.zeros_like(W3_t); db3 = torch.zeros_like(b3_t); dv2 = torch.zeros(B, hidden2)
    for t in reversed(range(T)):
        dW3_t = cs2[t].t() @ d_sum; db3_t = d_sum.sum(dim=0); ds2 = d_sum @ W3_t.t()
        dW3 = dW3 + dW3_t; db3 = db3 + db3_t
        diff = cv2[t] - threshold; surr = 0.5 * torch.exp(-0.5 * diff.abs())
        dv2_pre = ds2 * surr + dv2 * (1.0 - threshold * surr)
        dp2 = oma * dv2_pre; dW2 = cs1[t].t() @ dp2; db2 = dp2.sum(dim=0); ds1 = dp2 @ W2_t.t()
        dv2 = dv2_pre * alpha
        diff1 = cv1[t] - threshold; surr1 = 0.5 * torch.exp(-0.5 * diff1.abs())
        dv1_pre = ds1 * surr1 + torch.zeros(B, hidden1) * (1.0 - threshold * surr1)
        dp1 = oma * dv1_pre; dW1 = x.t() @ dp1; db1 = dp1.sum(dim=0)
    return [dW1, db1, dW2, db2, dW3, db3]

opt_t = torch.optim.Adam([W1_t, b1_t, W2_t, b2_t, W3_t, b3_t], lr=3e-3)

for step in range(110):
    indices = np.random.randint(0, n_train, size=B)
    # TORCH
    indices_t = torch.tensor(indices, dtype=torch.long)
    x_t = train_x_t[indices_t]; y_t = train_y_t[indices_t]
    output_t, stored_t = torch_forward(x_t)
    loss_t = torch.nn.functional.cross_entropy(output_t, y_t)
    grads_t = torch_backward(x_t, y_t, output_t, stored_t)
    opt_t.zero_grad()
    for p, g in zip([W1_t, b1_t, W2_t, b2_t, W3_t, b3_t], grads_t):
        p.grad = g
    opt_t.step()
    # ZYX
    indices_z = zyx.Tensor(indices)
    x_z = train_x_z.index_select(0, indices_z); y_z = train_y_z.index_select(0, indices_z)
    output_z, stored_z = model_z.forward_store(x_z)
    zyx.Tensor.realize_all()
    loss_z = output_z.cross_entropy(y_z.one_hot(num_classes), [-1]).mean()
    zyx.Tensor.realize_all()
    grads_z = model_z.backward(x_z, y_z, output_z, stored_z)
    opt_z.update(model_z, grads_z)
    zyx.Tensor.realize_all()
    if step % 10 == 9 or step == 0:
        print(f"Step {step+1:3d} | Loss t={loss_t.item():.6f} z={loss_z.numpy().item():.6f} | diff={abs(loss_t.item()-loss_z.numpy().item()):.2e}")
        # Check weights
        wz = [model_z.W1.numpy(), model_z.b1.numpy()]
        wt = [W1_t.numpy(), b1_t.numpy()]
        for i, name in enumerate(["W1", "b1"]):
            d = np.max(np.abs(wz[i] - wt[i]))
            print(f"  {name} weight diff: {d:.2e}")
        # Check output
        od = np.max(np.abs(output_z.numpy() - output_t.numpy()))
        print(f"  output diff: {od:.2e}")
        # Check gradients
        for i, name in enumerate(["dW1", "db1", "dW2", "db2", "dW3", "db3"]):
            gd = np.max(np.abs(grads_z[i].numpy() - grads_t[i].numpy()))
            if gd > 1e-4:
                print(f"  {name} grad diff: {gd:.2e}")
