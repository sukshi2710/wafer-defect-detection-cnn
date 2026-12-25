"""
Dataset pipeline for Semiconductor Wafer Defect Detection.

Supports:
1. Real WM-811K (LSWMD.pkl) dataset loading and preprocessing.
2. High-fidelity synthetic wafer defect generator simulating all 9 WM-811K defect classes.
3. Wafer map resizing, one-hot tensor encoding (3 channels: Blank, Normal, Defective).
4. Stratified splitting (Train / Val / Test) and data augmentation.
"""

import os
import pickle
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

# 9 Standard Defect Classes in WM-811K
DEFECT_CLASSES = [
    'Center',
    'Donut',
    'Edge-Loc',
    'Edge-Ring',
    'Loc',
    'Random',
    'Scratch',
    'Near-full',
    'none'
]

LABEL_TO_IDX = {cls_name: i for i, cls_name in enumerate(DEFECT_CLASSES)}
IDX_TO_LABEL = {i: cls_name for i, cls_name in enumerate(DEFECT_CLASSES)}


def create_circular_mask(img_size=(64, 64), radius=28.0, center=None):
    """
    Creates a boolean mask for a circular semiconductor wafer disk.
    
    Parameters:
        img_size (tuple): (height, width) of the wafer grid.
        radius (float): Radius of the wafer circle in die units.
        center (tuple): (cx, cy) wafer center coordinates.
        
    Returns:
        np.ndarray: Boolean 2D array (True inside wafer disk, False outside).
    """
    h, w = img_size
    if center is None:
        center = ((w - 1) / 2.0, (h - 1) / 2.0)
    cx, cy = center
    
    y, x = np.ogrid[:h, :w]
    dist_sq = (x - cx) ** 2 + (y - cy) ** 2
    return dist_sq <= (radius ** 2)


def generate_single_synthetic_wafer(defect_type, img_size=(64, 64), seed=None):
    """
    Synthesize a single realistic 64x64 wafer map for any specified defect class.
    
    Values:
        0: Background / Blank (outside circular wafer disk)
        1: Passing / Normal die
        2: Defective die
        
    Parameters:
        defect_type (str): Name of the defect class.
        img_size (tuple): Output grid dimensions (H, W).
        seed (int): Optional random seed for reproducibility.
        
    Returns:
        np.ndarray: 2D array of shape (H, W) with dtype uint8.
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()
        
    h, w = img_size
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    radius = rng.uniform(27.0, 29.0)
    
    # Base wafer: 0 outside circle, 1 inside circle
    wafer = np.zeros(img_size, dtype=np.uint8)
    mask = create_circular_mask(img_size, radius=radius, center=(cx, cy))
    wafer[mask] = 1
    
    # Baseline noise: occasional random passing die failure (<0.3%)
    noise_mask = (rng.rand(h, w) < 0.003) & mask
    wafer[noise_mask] = 2

    y, x = np.mgrid[:h, :w]
    dist_from_center = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    angle = np.arctan2(y - cy, x - cx)  # Range [-pi, pi]

    if defect_type == 'Center':
        # Defect cluster concentrated near wafer center
        sigma = rng.uniform(3.5, 6.5)
        prob = np.exp(- (dist_from_center ** 2) / (2 * (sigma ** 2)))
        prob = prob * rng.uniform(0.75, 0.95)
        defect_mask = (rng.rand(h, w) < prob) & mask
        wafer[defect_mask] = 2

    elif defect_type == 'Donut':
        # Toroidal ring defect around center with clear inner hole
        r_inner = rng.uniform(9.0, 13.0)
        r_outer = rng.uniform(17.0, 22.0)
        r_mid = (r_inner + r_outer) / 2.0
        width = (r_outer - r_inner) / 2.0
        prob = np.exp(- ((dist_from_center - r_mid) ** 2) / (2 * (width ** 2)))
        prob = prob * rng.uniform(0.75, 0.95)
        donut_band = (dist_from_center >= r_inner - 2) & (dist_from_center <= r_outer + 2)
        defect_mask = (rng.rand(h, w) < prob) & donut_band & mask
        wafer[defect_mask] = 2

    elif defect_type == 'Edge-Loc':
        # Localized defect cluster on the wafer perimeter
        target_angle = rng.uniform(-np.pi, np.pi)
        angle_spread = rng.uniform(0.25, 0.55)
        r_loc = rng.uniform(radius - 7.0, radius - 2.0)
        loc_x = cx + r_loc * np.cos(target_angle)
        loc_y = cy + r_loc * np.sin(target_angle)
        d_loc = np.sqrt((x - loc_x) ** 2 + (y - loc_y) ** 2)
        cluster_sigma = rng.uniform(3.0, 5.5)
        prob = np.exp(- (d_loc ** 2) / (2 * (cluster_sigma ** 2))) * rng.uniform(0.8, 0.95)
        defect_mask = (rng.rand(h, w) < prob) & mask
        wafer[defect_mask] = 2

    elif defect_type == 'Edge-Ring':
        # Annular defect band along the outermost periphery
        ring_thickness = rng.uniform(2.5, 4.5)
        inner_bound = radius - ring_thickness
        coverage_gap_start = rng.uniform(-np.pi, np.pi)
        coverage_gap_length = rng.uniform(0.0, np.pi / 3.0)  # sometimes full ring, sometimes small gap
        
        in_gap = (angle >= coverage_gap_start) & (angle <= (coverage_gap_start + coverage_gap_length))
        if coverage_gap_start + coverage_gap_length > np.pi:
            in_gap |= (angle <= (coverage_gap_start + coverage_gap_length - 2 * np.pi))
            
        edge_zone = (dist_from_center >= inner_bound) & (dist_from_center <= radius) & (~in_gap)
        prob = rng.uniform(0.70, 0.92)
        defect_mask = (rng.rand(h, w) < prob) & edge_zone & mask
        wafer[defect_mask] = 2

    elif defect_type == 'Loc':
        # Localized defect cluster away from both center and edge
        r_pos = rng.uniform(8.0, 18.0)
        th_pos = rng.uniform(-np.pi, np.pi)
        loc_x = cx + r_pos * np.cos(th_pos)
        loc_y = cy + r_pos * np.sin(th_pos)
        d_loc = np.sqrt((x - loc_x) ** 2 + (y - loc_y) ** 2)
        cluster_sigma = rng.uniform(3.0, 5.0)
        prob = np.exp(- (d_loc ** 2) / (2 * (cluster_sigma ** 2))) * rng.uniform(0.8, 0.95)
        defect_mask = (rng.rand(h, w) < prob) & mask
        wafer[defect_mask] = 2

    elif defect_type == 'Random':
        # High-entropy random defect scatter across the wafer
        prob = rng.uniform(0.06, 0.16)
        defect_mask = (rng.rand(h, w) < prob) & mask
        wafer[defect_mask] = 2

    elif defect_type == 'Scratch':
        # Continuous or semi-continuous scratch streak across dies
        start_r = rng.uniform(5.0, radius - 5.0)
        start_th = rng.uniform(-np.pi, np.pi)
        x0 = cx + start_r * np.cos(start_th)
        y0 = cy + start_r * np.sin(start_th)
        
        scratch_length = rng.uniform(15.0, 32.0)
        scratch_dir = rng.uniform(-np.pi, np.pi)
        curvature = rng.uniform(-0.03, 0.03)
        
        num_points = int(scratch_length * 2.5)
        for step in range(num_points):
            t = step / 2.5
            px = x0 + t * np.cos(scratch_dir) + curvature * (t ** 2) * (-np.sin(scratch_dir))
            py = y0 + t * np.sin(scratch_dir) + curvature * (t ** 2) * (np.cos(scratch_dir))
            
            ix, iy = int(round(px)), int(round(py))
            if 0 <= ix < w and 0 <= iy < h and mask[iy, ix]:
                if rng.rand() < 0.88:
                    wafer[iy, ix] = 2
                # Slightly broaden scratch with small brush
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    bx, by = ix + dx, iy + dy
                    if 0 <= bx < w and 0 <= by < h and mask[by, bx] and rng.rand() < 0.35:
                        wafer[by, bx] = 2

    elif defect_type == 'Near-full':
        # Massive yield disaster: 75% to 92% of all active dies are defective
        prob = rng.uniform(0.75, 0.92)
        defect_mask = (rng.rand(h, w) < prob) & mask
        wafer[defect_mask] = 2

    elif defect_type == 'none':
        # High-yield passing wafer: all dies normal, negligible noise
        clean_noise = (rng.rand(h, w) < 0.001) & mask
        wafer[clean_noise] = 2

    return wafer


def generate_synthetic_wafer_dataset(num_samples=4500, img_size=(64, 64), random_state=42):
    """
    Generates a balanced synthetic wafer defect dataset for all 9 classes.
    
    Parameters:
        num_samples (int): Total number of samples (split equally across 9 classes).
        img_size (tuple): (H, W) dimensions of each wafer map.
        random_state (int): Seed for reproducibility.
        
    Returns:
        tuple: (wafer_maps, labels)
            wafer_maps: np.ndarray of shape (num_samples, H, W) with values {0, 1, 2}.
            labels: np.ndarray of shape (num_samples,) containing class strings.
    """
    print(f"[Dataset] Generating synthetic wafer dataset: {num_samples} total samples...")
    rng = np.random.RandomState(random_state)
    samples_per_class = num_samples // len(DEFECT_CLASSES)
    
    wafer_list = []
    label_list = []
    
    for cls_name in DEFECT_CLASSES:
        for _ in range(samples_per_class):
            seed = rng.randint(0, 10000000)
            wafer = generate_single_synthetic_wafer(cls_name, img_size=img_size, seed=seed)
            wafer_list.append(wafer)
            label_list.append(cls_name)
            
    wafers = np.array(wafer_list, dtype=np.uint8)
    labels = np.array(label_list)
    
    # Shuffle dataset
    shuffle_idx = rng.permutation(len(wafers))
    wafers = wafers[shuffle_idx]
    labels = labels[shuffle_idx]
    
    print(f"[Dataset] Successfully generated {len(wafers)} synthetic wafer maps across {len(DEFECT_CLASSES)} classes.")
    return wafers, labels


def load_wm811k_dataset(data_path='data/LSWMD.pkl', img_size=(64, 64), max_samples=None):
    """
    Load and preprocess the real WM-811K (LSWMD.pkl) dataset.
    
    Parameters:
        data_path (str): File path to LSWMD.pkl.
        img_size (tuple): Target dimensions (64, 64).
        max_samples (int): Optional ceiling on samples loaded.
        
    Returns:
        tuple: (wafer_maps, labels) if found, else None.
    """
    if not os.path.exists(data_path):
        return None
        
    print(f"[Dataset] Found WM-811K dataset at '{data_path}'. Loading...")
    with open(data_path, 'rb') as f:
        df = pickle.load(f)
        
    print(f"[Dataset] Raw dataset size: {len(df)} records. Filtering labeled records...")
    
    # Filter rows with labeled failureType
    def extract_label(val):
        if isinstance(val, (list, np.ndarray)) and len(val) > 0:
            if isinstance(val[0], (list, np.ndarray)) and len(val[0]) > 0:
                return str(val[0][0])
            return str(val[0])
        elif isinstance(val, str) and len(val.strip()) > 0:
            return val.strip()
        return None

    df['clean_label'] = df['failureType'].apply(extract_label)
    df = df[df['clean_label'].isin(DEFECT_CLASSES)].copy()
    
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
        
    print(f"[Dataset] Labeled records found: {len(df)}. Resizing to {img_size}...")
    
    wafers = []
    labels = []
    
    for _, row in df.iterrows():
        raw_map = np.array(row['waferMap'], dtype=np.uint8)
        resized_map = cv2.resize(raw_map, img_size, interpolation=cv2.INTER_NEAREST)
        wafers.append(resized_map)
        labels.append(row['clean_label'])
        
    return np.array(wafers, dtype=np.uint8), np.array(labels)


def one_hot_encode_wafers(wafer_maps):
    """
    Converts 2D integer wafer maps {0, 1, 2} into 3-channel one-hot tensors:
        Channel 0: Blank / Background (outside wafer)
        Channel 1: Normal / Passing die
        Channel 2: Defective die
        
    Parameters:
        wafer_maps (np.ndarray): Shape (N, H, W) or (H, W).
        
    Returns:
        np.ndarray: One-hot encoded array of shape (N, H, W, 3) or (H, W, 3) in float32.
    """
    is_batch = (wafer_maps.ndim == 3)
    if not is_batch:
        wafer_maps = np.expand_dims(wafer_maps, axis=0)
        
    n, h, w = wafer_maps.shape
    one_hot = np.zeros((n, h, w, 3), dtype=np.float32)
    
    one_hot[..., 0] = (wafer_maps == 0).astype(np.float32)
    one_hot[..., 1] = (wafer_maps == 1).astype(np.float32)
    one_hot[..., 2] = (wafer_maps == 2).astype(np.float32)
    
    if not is_batch:
        return one_hot[0]
    return one_hot


def augment_wafers(wafers, labels, random_state=42):
    """
    Applies spatial rotation (90°, 180°, 270°) and flip augmentations.
    """
    rng = np.random.RandomState(random_state)
    aug_wafers = []
    aug_labels = []
    
    for w, l in zip(wafers, labels):
        # Always keep original
        aug_wafers.append(w)
        aug_labels.append(l)
        
        # Apply random spatial transformation
        k = rng.choice([1, 2, 3])
        rot = np.rot90(w, k=k)
        if rng.rand() > 0.5:
            rot = np.fliplr(rot)
        aug_wafers.append(rot)
        aug_labels.append(l)
        
    return np.array(aug_wafers, dtype=np.uint8), np.array(aug_labels)


def prepare_dataset(data_path='data/LSWMD.pkl', num_synthetic=4500, img_size=(64, 64),
                    cache_path='data/synthetic_wafer_data.npz', augment=False, random_state=42):
    """
    Loads real WM-811K or generates/loads synthetic dataset, performs stratified splitting
    (70% Train, 15% Validation, 15% Test), and applies one-hot encoding.
    
    Returns:
        tuple: (X_train, y_train, X_val, y_val, X_test, y_test, class_names)
    """
    # 1. Try loading real dataset
    data = load_wm811k_dataset(data_path=data_path, img_size=img_size)
    
    # 2. If not found, check cached synthetic data or generate new
    if data is None:
        if os.path.exists(cache_path):
            print(f"[Dataset] Loading cached synthetic dataset from '{cache_path}'...")
            loaded = np.load(cache_path, allow_pickle=True)
            wafers = loaded['wafers']
            labels = loaded['labels']
        else:
            print("[Dataset] Real WM-811K dataset not found. Generating high-quality synthetic fallback...")
            wafers, labels = generate_synthetic_wafer_dataset(
                num_samples=num_synthetic, img_size=img_size, random_state=random_state
            )
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.savez_compressed(cache_path, wafers=wafers, labels=labels)
            print(f"[Dataset] Cached synthetic dataset to '{cache_path}'.")
    else:
        wafers, labels = data
        
    # Convert labels to integer indices
    y_indices = np.array([LABEL_TO_IDX[l] for l in labels], dtype=np.int32)
    
    # Stratified split: 70% Train, 15% Val, 15% Test
    X_train_raw, X_temp_raw, y_train_idx, y_temp_idx = train_test_split(
        wafers, y_indices, test_size=0.30, random_state=random_state, stratify=y_indices
    )
    
    X_val_raw, X_test_raw, y_val_idx, y_test_idx = train_test_split(
        X_temp_raw, y_temp_idx, test_size=0.50, random_state=random_state, stratify=y_temp_idx
    )
    
    if augment:
        print("[Dataset] Applying rotation and flip augmentations to training set...")
        X_train_raw, y_train_idx = augment_wafers(X_train_raw, y_train_idx, random_state=random_state)
        
    print(f"[Dataset] Split sizes: Train={len(X_train_raw)}, Val={len(X_val_raw)}, Test={len(X_test_raw)}")
    
    # Convert to 3-channel one-hot tensors
    X_train = one_hot_encode_wafers(X_train_raw)
    X_val = one_hot_encode_wafers(X_val_raw)
    X_test = one_hot_encode_wafers(X_test_raw)
    
    # One-hot encode targets for categorical_crossentropy
    num_classes = len(DEFECT_CLASSES)
    y_train = np.eye(num_classes, dtype=np.float32)[y_train_idx]
    y_val = np.eye(num_classes, dtype=np.float32)[y_val_idx]
    y_test = np.eye(num_classes, dtype=np.float32)[y_test_idx]
    
    return X_train, y_train, X_val, y_val, X_test, y_test, DEFECT_CLASSES


if __name__ == "__main__":
    # Quick self-test
    X_tr, y_tr, X_v, y_v, X_te, y_te, classes = prepare_dataset(num_synthetic=900)
    print("Self-test passed! X_train shape:", X_tr.shape, "y_train shape:", y_tr.shape)
