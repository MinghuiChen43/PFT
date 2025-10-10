import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import linear_kernel

# 设置 NUMEXPR_MAX_THREADS 环境变量
import os
os.environ['NUMEXPR_MAX_THREADS'] = '64'  # 你可以根据需要调整这个值

import atexit

def compute_kl_divergence(feature1, feature2, weights=None):
    # Ensure the inputs are tensors
    if not isinstance(feature1, torch.Tensor):
        feature1 = torch.tensor(feature1)
    if not isinstance(feature2, torch.Tensor):
        feature2 = torch.tensor(feature2)
    
    # Convert features to probability distributions (e.g., using softmax)
    feature1 = F.softmax(feature1, dim=1)
    feature2 = F.softmax(feature2, dim=1)
    
    # Compute KL divergence for each sample
    kl_div = F.kl_div(feature1.log(), feature2, reduction='none').sum(dim=1)
    
    # Apply weights if provided
    if weights is not None:
        kl_div = kl_div * weights
    
    return kl_div.mean().item()

def compute_euclidean_distance(feature1, feature2, weights=None):
    # Ensure the inputs are tensors
    if not isinstance(feature1, torch.Tensor):
        feature1 = torch.tensor(feature1)
    if not isinstance(feature2, torch.Tensor):
        feature2 = torch.tensor(feature2)
    
    # Compute Euclidean distance for each sample
    distance = torch.norm(feature1 - feature2, dim=1)
    
    # Apply weights if provided
    if weights is not None:
        distance = distance * weights
    
    return distance.mean().item()

def compute_cosine_similarity(feature1, feature2, weights=None):
    # Ensure the inputs are tensors
    if not isinstance(feature1, torch.Tensor):
        feature1 = torch.tensor(feature1)
    if not isinstance(feature2, torch.Tensor):
        feature2 = torch.tensor(feature2)
    
    # Compute cosine similarity for each sample
    similarity = F.cosine_similarity(feature1, feature2, dim=1)
    
    # Apply weights if provided
    if weights is not None:
        similarity = similarity * weights
    
    return similarity.mean().item()

def weighted_centering(K, weights):
    n = K.shape[0]
    W = torch.diag(weights).to(dtype=K.dtype)
    unit = torch.ones([n, n], device=K.device, dtype=K.dtype)
    identity = torch.eye(n, device=K.device, dtype=K.dtype)
    H = identity - torch.mm(W, unit) / torch.sum(weights)
    return torch.mm(torch.mm(H, K), H)

def compute_cka(X, Y, weights=None):
    device = X.device  # Ensure all tensors are on the same device
    if weights is None:
        weights = torch.ones(X.shape[0], device=device)
    
    # Normalize weights
    weights = weights / torch.sum(weights)
    
    # Ensure X and Y are on the CPU for sklearn's linear_kernel function
    X_cpu = X.detach().cpu().numpy()
    Y_cpu = Y.detach().cpu().numpy()
    
    K_X = torch.tensor(linear_kernel(X_cpu, X_cpu), dtype=torch.float32, device=device)
    K_Y = torch.tensor(linear_kernel(Y_cpu, Y_cpu), dtype=torch.float32, device=device)
    
    K_X_centered = weighted_centering(K_X, weights)
    K_Y_centered = weighted_centering(K_Y, weights)
    
    numerator = torch.trace(torch.mm(K_X_centered.T, K_Y_centered))
    denominator = torch.sqrt(torch.trace(torch.mm(K_X_centered.T, K_X_centered)) * torch.trace(torch.mm(K_Y_centered.T, K_Y_centered)))
    
    if denominator == 0:
        return 0  # or return an appropriate default value
    
    return numerator / denominator

def cleanup():
    # 执行清理操作
    print("Cleaning up resources...")

# atexit.register(cleanup)

# Example usage
if __name__ == "__main__":
    # Example feature matrices from two networks
    feature1 = np.random.rand(10, 5)  # 10 samples, 5 features
    feature2 = np.random.rand(10, 5)  # 10 samples, 5 features
    
    # Convert to PyTorch tensors
    feature1 = torch.tensor(feature1, dtype=torch.float32)
    feature2 = torch.tensor(feature2, dtype=torch.float32)
    
    # Example weights
    weights = torch.tensor(np.random.rand(10), dtype=torch.float32)
    
    # Move tensors to GPU if available
    if torch.cuda.is_available():
        feature1 = feature1.to('cuda')
        feature2 = feature2.to('cuda')
        weights = weights.to('cuda')
    
    # Compute weighted CKA
    cka_value = compute_weighted_cka(feature1, feature2, weights)
    print(f"Weighted CKA Similarity: {cka_value}")

    cosine_sim = compute_cosine_similarity(feature1, feature2, weights)
    print(f"Cosine Similarity: {cosine_sim}")

    euclidean_dist = compute_euclidean_distance(feature1, feature2, weights)
    print(f"Euclidean Distance: {euclidean_dist}")

    kl_div = compute_kl_divergence(feature1, feature2, weights)
    print(f"KL Divergence: {kl_div}")
