import numpy as np

def augment_data(X, y, num_augments=10, noise_level=0.05):
    """
    Gaussian Noise Injection augmentation.
    Creates synthetic samples by adding random noise to features.
    """
    X_aug_list = [X]
    y_aug_list = [y]
    
    print(f"Augmenting data: {num_augments}x expansion with noise_level={noise_level}")
    
    for _ in range(num_augments):
        noise = np.random.normal(0, noise_level, X.shape)
        X_new = X + noise
        X_aug_list.append(X_new)
        y_aug_list.append(y)
        
    X_combined = np.concatenate(X_aug_list, axis=0)
    y_combined = np.concatenate(y_aug_list, axis=0)
    
    return X_combined, y_combined


def mixup_augment(X, y, num_augments=5, alpha=0.4):
    """
    Mixup augmentation for regression.
    Blends pairs of samples: X_new = λ*X_i + (1-λ)*X_j, y_new = λ*y_i + (1-λ)*y_j
    
    Args:
        X: Features (N, Seq, Features)
        y: Targets (N,)
        num_augments: Number of augmented samples per original
        alpha: Beta distribution parameter (higher = more mixing)
    """
    n_samples = len(X)
    X_aug_list = [X]
    y_aug_list = [y]
    
    print(f"Mixup augmentation: {num_augments}x expansion with alpha={alpha}")
    
    for _ in range(num_augments):
        # Sample mixing coefficients from Beta distribution
        lambdas = np.random.beta(alpha, alpha, n_samples)
        
        # Random shuffle indices for pairing
        indices = np.random.permutation(n_samples)
        
        # Create mixed samples
        X_mixed = np.zeros_like(X)
        y_mixed = np.zeros_like(y)
        
        for i in range(n_samples):
            lam = lambdas[i]
            j = indices[i]
            X_mixed[i] = lam * X[i] + (1 - lam) * X[j]
            y_mixed[i] = lam * y[i] + (1 - lam) * y[j]
        
        X_aug_list.append(X_mixed)
        y_aug_list.append(y_mixed)
    
    X_combined = np.concatenate(X_aug_list, axis=0)
    y_combined = np.concatenate(y_aug_list, axis=0)
    
    return X_combined, y_combined


def combined_augment(X, y, noise_augments=5, mixup_augments=5, noise_level=0.05, alpha=0.4):
    """
    Combines Gaussian Noise + Mixup augmentation.
    First applies noise, then applies Mixup on the expanded dataset.
    """
    # Step 1: Gaussian noise augmentation
    X_noise, y_noise = augment_data(X, y, num_augments=noise_augments, noise_level=noise_level)
    
    # Step 2: Mixup on the noise-augmented data
    X_final, y_final = mixup_augment(X_noise, y_noise, num_augments=mixup_augments, alpha=alpha)
    
    print(f"Combined augmentation: {len(X)} -> {len(X_final)} samples")
    return X_final, y_final
