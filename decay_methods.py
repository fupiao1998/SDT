import torch
import torch.nn.functional as F
import torch.nn as nn


def original_1d_decay(x: torch.Tensor, h: int = None, w: int = None) -> torch.Tensor:
    """
    Original 1D FOX decay method.
    
    Args:
        x (torch.Tensor): The input data tensor with shape (b, d, h*w).
        h, w: Not used for 1D decay, kept for interface consistency.
    
    Returns:
        torch.Tensor: The 1D decay mask with shape (b, d, h*w, h*w).
    """
    b, d, n = x.shape
    
    # Apply logsigmoid
    forget_strength = F.logsigmoid(x)  # (b, d, h*w)
    
    # Compute cumulative sum along sequence dimension
    log_lambda = torch.cumsum(forget_strength, dim=-1)  # (b, d, h*w)
    
    # Compute pairwise differences
    log_lambda_i = log_lambda.unsqueeze(-1)  # (b, d, h*w, 1)
    log_lambda_j = log_lambda.unsqueeze(-2)  # (b, d, 1, h*w)
    
    return -torch.abs(log_lambda_i - log_lambda_j)  # (b, d, h*w, h*w)


def data_dependent_decay_2d(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """
    Generates the 2D data-dependent decay mask using h/w decomposition.

    Args:
        x (torch.Tensor): The input data tensor with shape (b, d, h*w).
        h (int): The height of the 2D grid.
        w (int): The width of the 2D grid.

    Returns:
        torch.Tensor: The data-dependent decay mask with shape (b, d, h*w, h*w).
    """
    b, d, n = x.shape
    assert n == h * w, f"Input sequence length n={n} does not match h*w={h*w}."

    # Reshape to 2D grid
    decay_grid = x.reshape(b, d, h, w)  # (b, d, h, w)

    # Average along width and height dimensions
    decay_h = torch.mean(decay_grid, dim=3)  # (b, d, h) - average along width
    decay_w = torch.mean(decay_grid, dim=2)  # (b, d, w) - average along height

    # Apply logsigmoid and compute cumulative sum
    decay_h_cumsum = torch.cumsum(F.logsigmoid(decay_h), dim=-1)  # (b, d, h)
    decay_w_cumsum = torch.cumsum(F.logsigmoid(decay_w), dim=-1)  # (b, d, w)

    # Compute pairwise differences
    dist_h = decay_h_cumsum.unsqueeze(-1) - decay_h_cumsum.unsqueeze(-2)  # (b, d, h, h)
    dist_w = decay_w_cumsum.unsqueeze(-1) - decay_w_cumsum.unsqueeze(-2)  # (b, d, w, w)

    # Expand to full 2D grid
    dist_h_expanded = dist_h.unsqueeze(3).unsqueeze(5).expand(b, d, h, w, h, w)  # (b, d, h, w, h, w)
    dist_w_expanded = dist_w.unsqueeze(2).unsqueeze(4).expand(b, d, h, w, h, w)  # (b, d, h, w, h, w)
    
    # Combine and reshape
    combined_dist = dist_h_expanded + dist_w_expanded  # (b, d, h, w, h, w)
    final_mask = combined_dist.reshape(b, d, h * w, h * w)  # (b, d, h*w, h*w)

    return -torch.abs(final_mask)  # Return negative for decay (consistent with FOX)


def simple_spatial_2d_decay(x: torch.Tensor, h: int, w: int, decay_factor: float = 0.1, 
                           distance_type: str = 'manhattan', combine_method: str = 'mean') -> torch.Tensor:
    """
    Computes 2D spatial decay mask using spatial distance and data-dependent forgetting.

    Args:
        x (torch.Tensor): The input data tensor with shape (b, d, h*w).
        h (int): The height of the 2D grid.
        w (int): The width of the 2D grid.
        decay_factor (float): Scaling factor for the decay effect.
        distance_type (str): Type of distance metric ('manhattan', 'euclidean', 'chebyshev').
        combine_method (str): How to combine forgetting strengths ('mean', 'max', 'min', 'product').

    Returns:
        torch.Tensor: The spatial decay mask with shape (b, d, h*w, h*w).
    """
    b, d, n = x.shape
    assert n == h * w, f"Input sequence length n={n} does not match h*w={h*w}."

    # Apply logsigmoid for data-dependent forgetting strength
    forget_strength = F.logsigmoid(x)  # (b, d, h*w)

    # Compute spatial distance matrix
    spatial_dist = _compute_spatial_distance(h, w, x.device, distance_type)  # (h*w, h*w)

    # Combine forgetting strengths for all position pairs
    combined_forget = _combine_forget_strength(forget_strength, combine_method)  # (b, d, h*w, h*w)

    # Combine spatial distance and data-dependent forgetting
    spatial_dist_expanded = spatial_dist.unsqueeze(0).unsqueeze(0)  # (1, 1, h*w, h*w)
    decay_mask = combined_forget * spatial_dist_expanded * decay_factor

    return -torch.abs(decay_mask)  # Return negative for decay


def _compute_spatial_distance(h: int, w: int, device: torch.device, distance_type: str) -> torch.Tensor:
    """Helper function to compute spatial distance matrix."""
    # Create position indices
    pos_h, pos_w = torch.meshgrid(
        torch.arange(h, device=device), 
        torch.arange(w, device=device), 
        indexing='ij'
    )
    pos_h = pos_h.flatten()  # (h*w,)
    pos_w = pos_w.flatten()  # (h*w,)

    # Compute distance based on type
    if distance_type == 'manhattan':
        dist_h = (pos_h.unsqueeze(1) - pos_h.unsqueeze(0)).abs()
        dist_w = (pos_w.unsqueeze(1) - pos_w.unsqueeze(0)).abs()
        spatial_dist = dist_h + dist_w
    elif distance_type == 'euclidean':
        dist_h = (pos_h.unsqueeze(1) - pos_h.unsqueeze(0)).float()
        dist_w = (pos_w.unsqueeze(1) - pos_w.unsqueeze(0)).float()
        spatial_dist = torch.sqrt(dist_h**2 + dist_w**2)
    elif distance_type == 'chebyshev':
        dist_h = (pos_h.unsqueeze(1) - pos_h.unsqueeze(0)).abs()
        dist_w = (pos_w.unsqueeze(1) - pos_w.unsqueeze(0)).abs()
        spatial_dist = torch.max(dist_h, dist_w)
    else:
        raise ValueError(f"Unsupported distance type: {distance_type}")

    return spatial_dist.float()


def _combine_forget_strength(forget_strength: torch.Tensor, combine_method: str = 'mean') -> torch.Tensor:
    """Helper function to combine forgetting strengths for position pairs."""
    # forget_strength: (b, d, h*w)
    
    forget_i = forget_strength.unsqueeze(-1)  # (b, d, h*w, 1)
    forget_j = forget_strength.unsqueeze(-2)  # (b, d, 1, h*w)
    
    if combine_method == 'mean':
        combined = (forget_i + forget_j) / 2
    elif combine_method == 'max':
        combined = torch.max(forget_i, forget_j)
    elif combine_method == 'min':
        combined = torch.min(forget_i, forget_j)
    elif combine_method == 'product':
        combined = forget_i * forget_j
    else:
        raise ValueError(f"Unsupported combine method: {combine_method}")
        
    return combined  # (b, d, h*w, h*w)


def get_decay_methods(decay_type: str, **kwargs) -> callable:
    """
    Get the decay computation function based on the decay type.
    
    Args:
        decay_type (str): Type of decay method. Options include:
            - 'original_1d': Original 1D FOX decay
            - 'hw_decomp': 2D decay using h/w decomposition
            - 'spatial': 2D decay using spatial distance
        **kwargs: Additional arguments for specific decay methods
    
    Returns:
        callable: The decay computation function
    
    Available decay methods:
        - 'original_1d': Original 1D FOX decay method
        - 'hw_decomp': 2D decay using height/width decomposition
        - 'spatial': 2D decay using spatial distance and data-dependent forgetting
    
    Example:
        >>> decay_fn = get_decay_methods('original_1d')
        >>> decay_mask = decay_fn(x, h, w)
        
        >>> decay_fn = get_decay_methods('spatial', decay_factor=0.1, distance_type='euclidean')
        >>> decay_mask = decay_fn(x, h, w)
    """
    
    if decay_type == 'original_1d':
        def decay_fn(x, h=None, w=None):
            return original_1d_decay(x, h, w)
        return decay_fn
    
    elif decay_type == 'hw_decomp':
        def decay_fn(x, h, w):
            return data_dependent_decay_2d(x, h, w)
        return decay_fn
    
    elif decay_type == 'spatial':
        def decay_fn(x, h, w):
            decay_factor = kwargs.get('decay_factor', 0.1)
            distance_type = kwargs.get('distance_type', 'manhattan')
            combine_method = kwargs.get('combine_method', 'mean')
            return simple_spatial_2d_decay(x, h, w, decay_factor, distance_type, combine_method)
        return decay_fn
    
    elif decay_type == 'zero':
        def decay_fn(x, h=None, w=None):
            b, d, hw = x.size()  # 获取 x 的尺寸
            # 创建一个全零的张量，形状为 (b, d, h*w, h*w)
            zeros_tensor = torch.zeros(b, d, hw, hw, device=x.device, dtype=x.dtype)
            return zeros_tensor
        return decay_fn

    else:
        raise ValueError(f"Unknown decay type: {decay_type}. "
                        f"Available types: 'original_1d', 'hw_decomp', 'spatial', 'none'")


def compute_decay_mask(x: torch.Tensor, h: int, w: int, decay_type: str, **kwargs) -> torch.Tensor:
    """
    Convenience function to directly compute decay mask.
    
    Args:
        x (torch.Tensor): The input data tensor with shape (b, d, h*w).
        h (int): The height of the 2D grid.
        w (int): The width of the 2D grid.
        decay_type (str): Type of decay method.
        **kwargs: Additional arguments for specific decay methods.
    
    Returns:
        torch.Tensor: The decay mask with shape (b, d, h*w, h*w).
    """
    decay_fn = get_decay_methods(decay_type, **kwargs)
    return decay_fn(x, h, w)


# 使用示例和测试
if __name__ == "__main__":
    # Test data
    b, d, h, w = 2, 4, 8, 8
    x = torch.randn(b, d, h*w)
    
    # Test different decay methods
    print("Testing decay methods:")
    
    # Original 1D decay
    decay_1d = compute_decay_mask(x, h, w, 'original_1d')
    print(f"Original 1D decay shape: {decay_1d.shape}")
    
    # H/W decomposition 2D decay
    decay_hw = compute_decay_mask(x, h, w, 'hw_decomp')
    print(f"H/W decomposition 2D decay shape: {decay_hw.shape}")
    
    # Spatial 2D decay
    decay_spatial = compute_decay_mask(x, h, w, 'spatial', 
                                     decay_factor=0.1, 
                                     distance_type='manhattan', 
                                     combine_method='mean')
    print(f"Spatial 2D decay shape: {decay_spatial.shape}")
    
    # Test with different parameters
    decay_spatial_euc = compute_decay_mask(x, h, w, 'spatial', 
                                          decay_factor=0.05, 
                                          distance_type='euclidean', 
                                          combine_method='max')
    print(f"Spatial 2D decay (euclidean, max) shape: {decay_spatial_euc.shape}")
    
    print("All tests passed!")