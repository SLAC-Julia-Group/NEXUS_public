"""
Physics calculations for HEP data transformations.
"""

import numpy as np
from typing import Dict, List, Tuple


# Small epsilon to prevent numerical issues
EPSILON = 1e-10


def safe_divide(numerator: np.ndarray, denominator: np.ndarray,
                fill_value: float = 0.0) -> np.ndarray:
    """
    Safely divide two arrays, replacing inf/nan with fill_value.

    Args:
        numerator: Numerator array
        denominator: Denominator array
        fill_value: Value to use when division is invalid

    Returns:
        Result of division with invalid values replaced
    """
    result = np.divide(numerator, denominator,
                      out=np.full_like(numerator, fill_value, dtype=float),
                      where=np.abs(denominator) > EPSILON)
    return result


def calculate_momentum(qOverP: np.ndarray) -> np.ndarray:
    """
    Calculate momentum magnitude from charge over momentum.

    p = |1 / (q/p)|

    Args:
        qOverP: Charge divided by momentum (q/p) in units of e/keV

    Returns:
        Momentum magnitude in keV
    """
    # Handle zero or very small qOverP
    p = safe_divide(np.ones_like(qOverP), np.abs(qOverP), fill_value=0.0)
    return p


def calculate_pt(qOverP: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """
    Calculate transverse momentum from q/p and theta.

    p_T = |1 / (q/p)| * sin(theta) / 1e6

    Args:
        qOverP: Charge divided by momentum (q/p) in units of e/keV
        theta: Polar angle in radians

    Returns:
        Transverse momentum in GeV
    """
    # Clip theta to avoid numerical issues at poles
    theta_safe = np.clip(theta, EPSILON, np.pi - EPSILON)

    # Calculate momentum in keV
    p_keV = safe_divide(np.ones_like(qOverP), np.abs(qOverP), fill_value=0.0)

    # Convert to GeV and calculate pT
    pt = p_keV * np.sin(theta_safe) / 1e6

    return pt


def calculate_eta(theta: np.ndarray) -> np.ndarray:
    """
    Calculate pseudorapidity from polar angle theta.

    eta = -ln(tan(theta/2))

    Args:
        theta: Polar angle in radians (0 to pi)

    Returns:
        Pseudorapidity (eta)
    """
    # Clip theta to avoid singularities at 0 and pi
    # theta = 0 -> eta = +inf, theta = pi -> eta = -inf
    theta_safe = np.clip(theta, EPSILON, np.pi - EPSILON)

    # Calculate eta = -ln(tan(theta/2))
    tan_half_theta = np.tan(theta_safe / 2.0)
    eta = -np.log(tan_half_theta)

    # Clip eta to reasonable range [-10, 10] for safety
    eta = np.clip(eta, -10.0, 10.0)

    return eta


def calculate_phi(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Calculate azimuthal angle phi from x and y components.

    Args:
        x: X-component
        y: Y-component

    Returns:
        Azimuthal angle phi in radians [-pi, pi]
    """
    phi = np.arctan2(y, x)
    return phi


def calculate_mass(pt: np.ndarray, eta: np.ndarray, phi: np.ndarray,
                   energy: np.ndarray) -> np.ndarray:
    """
    Calculate invariant mass from 4-momentum components.

    m = sqrt(E^2 - p^2) where p^2 = px^2 + py^2 + pz^2

    Args:
        pt: Transverse momentum
        eta: Pseudorapidity
        phi: Azimuthal angle
        energy: Energy

    Returns:
        Invariant mass
    """
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)

    p_squared = px**2 + py**2 + pz**2
    m_squared = energy**2 - p_squared

    # Mass squared should be non-negative
    m_squared = np.maximum(m_squared, 0.0)
    mass = np.sqrt(m_squared)

    return mass


def delta_r(eta1: np.ndarray, phi1: np.ndarray,
            eta2: np.ndarray, phi2: np.ndarray) -> np.ndarray:
    """
    Calculate delta R between two objects.

    Delta R = sqrt((eta1 - eta2)^2 + (phi1 - phi2)^2)

    Args:
        eta1: Pseudorapidity of first object
        phi1: Azimuthal angle of first object
        eta2: Pseudorapidity of second object
        phi2: Azimuthal angle of second object

    Returns:
        Delta R distance
    """
    delta_eta = eta1 - eta2
    delta_phi = phi1 - phi2

    # Wrap phi difference to [-pi, pi]
    delta_phi = np.arctan2(np.sin(delta_phi), np.cos(delta_phi))

    dr = np.sqrt(delta_eta**2 + delta_phi**2)
    return dr


def apply_padding(data: np.ndarray, max_length: int,
                 padding_value: float = 0.0) -> np.ndarray:
    """
    Pad or truncate array to fixed length.

    Args:
        data: Input array of shape (current_length, n_features)
        max_length: Target length
        padding_value: Value to use for padding

    Returns:
        Padded/truncated array of shape (max_length, n_features)
    """
    current_length = len(data)

    if current_length == max_length:
        return data
    elif current_length > max_length:
        # Truncate (keep first max_length entries)
        return data[:max_length]
    else:
        # Pad
        if data.ndim == 1:
            padding = np.full(max_length - current_length, padding_value, dtype=data.dtype)
            return np.concatenate([data, padding])
        else:
            n_features = data.shape[1]
            padding = np.full((max_length - current_length, n_features),
                            padding_value, dtype=data.dtype)
            return np.concatenate([data, padding], axis=0)


def create_padding_mask(lengths: np.ndarray, max_length: int) -> np.ndarray:
    """
    Create padding mask for variable-length sequences.

    Args:
        lengths: Array of actual sequence lengths
        max_length: Maximum sequence length

    Returns:
        Boolean mask of shape (batch_size, max_length) where True = valid, False = padding
    """
    batch_size = len(lengths)
    mask = np.arange(max_length)[None, :] < lengths[:, None]
    return mask


def normalize_features(data: np.ndarray, mean: np.ndarray = None,
                      std: np.ndarray = None,
                      epsilon: float = 1e-8) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize features to zero mean and unit variance.

    Args:
        data: Input data of shape (..., n_features)
        mean: Pre-computed mean (if None, compute from data)
        std: Pre-computed std (if None, compute from data)
        epsilon: Small value to prevent division by zero

    Returns:
        Tuple of (normalized_data, mean, std)
    """
    if mean is None:
        mean = np.mean(data, axis=0)
    if std is None:
        std = np.std(data, axis=0)

    # Prevent division by zero
    std = np.maximum(std, epsilon)

    normalized = (data - mean) / std

    return normalized, mean, std


def inverse_normalize(normalized_data: np.ndarray, mean: np.ndarray,
                     std: np.ndarray) -> np.ndarray:
    """
    Inverse normalization to original scale.

    Args:
        normalized_data: Normalized data
        mean: Mean used for normalization
        std: Std used for normalization

    Returns:
        De-normalized data
    """
    return normalized_data * std + mean


def compute_event_targets(
    tracks: np.ndarray,
    masks: np.ndarray,
    feature_names: List[str],
    target_names: List[str]
) -> Dict[str, np.ndarray]:
    """
    Compute event-level physics quantities from track-level data.

    Args:
        tracks: (n_events, max_tracks, n_features) - track array
        masks: (n_events, max_tracks) bool - valid track mask
        feature_names: list of feature names matching tracks dim 2
        target_names: list of targets to compute. Supported:
            - 'scalar_sum_pt': Sigma |pT|
            - 'vector_sum_pt': |Sigma(pT*cos(phi), pT*sin(phi))| (MET proxy)
            - 'scalar_sum_p': |Sigma(px, py, pz)|
            - 'n_tracks': number of valid tracks per event

    Returns:
        dict of {target_name: (n_events,) ndarray}
    """
    n_events = tracks.shape[0]
    results = {}

    # Check which features we need
    needs_pt_phi = any(t in target_names for t in ['scalar_sum_pt', 'vector_sum_pt', 'scalar_sum_p'])
    needs_eta = 'scalar_sum_p' in target_names

    if needs_pt_phi:
        try:
            pt_idx = feature_names.index('pt')
            phi_idx = feature_names.index('phi')
        except ValueError as e:
            raise ValueError(f"Features 'pt' and 'phi' required for target computation: {e}")

    if needs_eta:
        try:
            eta_idx = feature_names.index('eta')
        except ValueError as e:
            raise ValueError(f"Feature 'eta' required for scalar_sum_p: {e}")

    # Compute n_tracks (simple, vectorized)
    if 'n_tracks' in target_names:
        results['n_tracks'] = masks.sum(axis=1).astype(np.float32)

    # Compute pT-based targets
    if needs_pt_phi:
        scalar_sum_pt = np.zeros(n_events, dtype=np.float64)
        vector_sum_pt = np.zeros(n_events, dtype=np.float64)
        scalar_sum_p = np.zeros(n_events, dtype=np.float64)

        for i in range(n_events):
            valid = masks[i]
            pt = tracks[i, valid, pt_idx]
            phi = tracks[i, valid, phi_idx]

            px = pt * np.cos(phi)
            py = pt * np.sin(phi)
            px_sum = np.sum(px)
            py_sum = np.sum(py)

            scalar_sum_pt[i] = np.sum(pt)
            vector_sum_pt[i] = np.sqrt(px_sum**2 + py_sum**2)

            if needs_eta:
                eta = tracks[i, valid, eta_idx]
                pz = pt * np.sinh(eta)
                pz_sum = np.sum(pz)
                scalar_sum_p[i] = np.sqrt(px_sum**2 + py_sum**2 + pz_sum**2)

        if 'scalar_sum_pt' in target_names:
            results['scalar_sum_pt'] = scalar_sum_pt.astype(np.float32)
        if 'vector_sum_pt' in target_names:
            results['vector_sum_pt'] = vector_sum_pt.astype(np.float32)
        if 'scalar_sum_p' in target_names:
            results['scalar_sum_p'] = scalar_sum_p.astype(np.float32)

    # Validate all requested targets were computed
    missing = set(target_names) - set(results.keys())
    if missing:
        raise ValueError(
            f"Unknown target(s): {missing}. "
            f"Supported: scalar_sum_pt, vector_sum_pt, scalar_sum_p, n_tracks"
        )

    return results


def apply_preprocessing(data: np.ndarray, method: str, **kwargs) -> np.ndarray:
    """
    Apply preprocessing transformation.

    Methods:
        - "none": No preprocessing
        - "log": log(add + data/scale) / divisor - unified log transform (add, scale, divisor optional, defaults: add=1.0, scale=1.0, divisor=1.0)
        - "arcsinh": arcsinh(data) / divisor (divisor optional, defaults to 1.0)
        - "tanh": tanh(data / scale) - compress to [-1, 1], strong suppression of outliers (scale optional, defaults to 50.0)
        - "linear_tanh": data/a + tanh(data/b) - linear scaling with tanh saturation (a, b optional, defaults: a=10.0, b=100.0)
        - "sqrt": sqrt(data) - mild compression for positive heavy-tailed data
        - "scale": data / divisor
        - "standardize": z-score (mean=0, std=1)
        - "minmax": scale to [0, 1]
    """
    if method == "none":
        return data
    elif method == "log":
        add = kwargs.get("add", 1.0)
        scale = kwargs.get("scale", 1.0)
        divisor = kwargs.get("divisor", 1.0)
        # Use log1p for numerical stability when add is close to 1 and scale is used
        if add == 1.0 and scale != 1.0:
            # This is the shifted_log case: log(1 + x/scale)
            return np.log1p(data / scale) / divisor
        else:
            # General case: log(add + x/scale)
            return np.log(add + data / scale) / divisor
    elif method == "arcsinh":
        divisor = kwargs.get("divisor", 1.0)
        return np.arcsinh(data) / divisor
    elif method == "tanh":
        scale = kwargs.get("scale", 50.0)
        return np.tanh(data / scale)
    elif method == "linear_tanh":
        a = kwargs.get("a", 10.0)
        b = kwargs.get("b", 100.0)
        return data / a + np.tanh(data / b)
    elif method == "sqrt":
        return np.sqrt(np.maximum(data, 0))  # Ensure non-negative for sqrt
    elif method == "scale":
        divisor = kwargs.get("divisor", 1.0)
        return data / divisor
    elif method == "standardize":
        mean = kwargs.get("mean", np.mean(data))
        std = kwargs.get("std", np.std(data))
        std = np.maximum(std, 1e-8)
        return (data - mean) / std
    elif method == "minmax":
        vmin = kwargs.get("min", np.min(data))
        vmax = kwargs.get("max", np.max(data))
        range_val = vmax - vmin
        if range_val < 1e-8:
            return np.zeros_like(data)
        return (data - vmin) / range_val
    else:
        raise ValueError(f"Unknown method: {method}")
