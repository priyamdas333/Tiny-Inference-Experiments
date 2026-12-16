import time, statistics, torch

torch.manual_seed(0)
n, d_model, d_k = 1024, 512, 64
X = torch.randn(n, d_model)
Wq, Wk, Wv = (torch.randn(d_model, d_k) * d_model ** -0.5 for _ in range(3))

def attend(q, k, v):
    return torch.softmax(q @ k.T / d_k ** 0.5, dim=-1) @ v

def naive():
    for t in range(n):
        out = attend(X[t:t+1] @ Wq, X[:t+1] @ Wk, X[:t+1] @ Wv)
    return out

def cached():
    k, v = torch.empty(n, d_k), torch.empty(n, d_k)
    for t in range(n):
        k[t], v[t] = X[t] @ Wk, X[t] @ Wv
        out = attend(X[t:t+1] @ Wq, k[:t+1], v[:t+1])
    return out

def timed(f):
    s = time.perf_counter(); f(); return time.perf_counter() - s

with torch.inference_mode():
    assert torch.allclose(naive(), cached(), atol=1e-4)  # same output, also warms up
    a = statistics.median(timed(naive) for _ in range(7))
    b = statistics.median(timed(cached) for _ in range(7))

print(f"Naive {a:.4f}s | KV cache {b:.4f}s | X = {a/b:.1f}x")
