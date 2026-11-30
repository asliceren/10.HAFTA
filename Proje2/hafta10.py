import cv2
import numpy as np
import matplotlib.pyplot as plt

def custom_block_matching(imgL, imgR, block_size=15, max_disparity=32):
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
            
        abs_diff = np.abs(left_pad - shifted_right)
        sad = cv2.boxFilter(abs_diff, ddepth=-1, ksize=(block_size, block_size), normalize=False)
        cost_volume[:, :, d] = sad[half_block:half_block+h, half_block:half_block+w]
        
    disparity_map = np.argmin(cost_volume, axis=2).astype(np.float32)
    return disparity_map

imgL = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
imgR = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

my_disparity = custom_block_matching(imgL, imgR, block_size=15, max_disparity=32)
my_disp_vis = cv2.normalize(my_disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(imgL, cmap='gray')
axes[0].set_title("1. Resim (Sol - col1)")
axes[0].axis('off')

axes[1].imshow(imgR, cmap='gray')
axes[1].set_title("3. Resim (Sag - col3)")
axes[1].axis('off')

im = axes[2].imshow(my_disp_vis, cmap='jet')
axes[2].set_title("Kendi Blok Eslestirme (SAD) Haritamiz")
axes[2].axis('off')
plt.colorbar(im, ax=axes[2], fraction=0.046)

plt.tight_layout()
plt.show()