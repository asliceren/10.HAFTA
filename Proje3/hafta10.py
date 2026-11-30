import cv2
import numpy as np
import matplotlib.pyplot as plt

def metric_sad(left_pad, shifted_right, block_size):
    abs_diff = np.abs(left_pad - shifted_right)
    return cv2.boxFilter(abs_diff, ddepth=-1, ksize=(block_size, block_size), normalize=False)

def metric_ssd(left_pad, shifted_right, block_size):
    sq_diff = (left_pad - shifted_right) ** 2
    return cv2.boxFilter(sq_diff, ddepth=-1, ksize=(block_size, block_size), normalize=False)

def metric_zncc(left_pad, shifted_right, block_size):
    eps = 1e-5
    ksize = (block_size, block_size)
    
    mean_l = cv2.boxFilter(left_pad, ddepth=-1, ksize=ksize, normalize=True)
    mean_r = cv2.boxFilter(shifted_right, ddepth=-1, ksize=ksize, normalize=True)
    
    diff_l = left_pad - mean_l
    diff_r = shifted_right - mean_r
    
    num = cv2.boxFilter(diff_l * diff_r, ddepth=-1, ksize=ksize, normalize=True)
    var_l = cv2.boxFilter(diff_l ** 2, ddepth=-1, ksize=ksize, normalize=True)
    var_r = cv2.boxFilter(diff_r ** 2, ddepth=-1, ksize=ksize, normalize=True)
    
    zncc = num / (np.sqrt(var_l * var_r) + eps)
    return -zncc

def custom_block_matching(imgL, imgR, metric_func, block_size=15, max_disparity=32):
    left = imgL.astype(np.float32)
    right = imgR.astype(np.float32)
    
    h, w = left.shape
    half_block = block_size // 2
    
    left_pad = np.pad(left, half_block, mode='constant', constant_values=0)
    right_pad = np.pad(right, half_block, mode='constant', constant_values=0)
    
    cost_volume = np.full((h, w, max_disparity), np.inf, dtype=np.float32)
    
    for d in range(max_disparity):
        if d == 0:
            shifted_right = right_pad
        else:
            shifted_right = np.zeros_like(right_pad)
            shifted_right[:, d:] = right_pad[:, :-d]
            
        cost = metric_func(left_pad, shifted_right, block_size)
        cost_volume[:, :, d] = cost[half_block:half_block+h, half_block:half_block+w]
        
    disparity_map = np.argmin(cost_volume, axis=2).astype(np.float32)
    return disparity_map

imgL = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
imgR = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

methods = [
    ("SAD (Sum of Absolute Differences)", metric_sad),
    ("SSD (Sum of Squared Differences)", metric_ssd),
    ("ZNCC (Zero-Mean Normalized Cross-Correlation)", metric_zncc)
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for idx, (title, func_ptr) in enumerate(methods):
    disp = custom_block_matching(imgL, imgR, func_ptr, block_size=15, max_disparity=32)
    disp_vis = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    
    im = axes[idx].imshow(disp_vis, cmap='jet')
    axes[idx].set_title(title)
    axes[idx].axis('off')
    plt.colorbar(im, ax=axes[idx], fraction=0.046)

plt.tight_layout()
plt.show()
