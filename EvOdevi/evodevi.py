import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

def sparse_stereo_matching(imgL, imgR, block_size=11, max_disparity=32, low_thresh=50, high_thresh=150):
    start_time = time.time()
    
    edgesL = cv2.Canny(imgL, low_thresh, high_thresh)
    edgesR = cv2.Canny(imgR, low_thresh, high_thresh)
    
    left = imgL.astype(np.float32)
    right = imgR.astype(np.float32)
    h, w = left.shape
    half = block_size // 2
    
    left_pad = np.pad(left, half, mode='constant', constant_values=0)
    right_pad = np.pad(right, half, mode='constant', constant_values=0)
    
    sparse_disp = np.zeros((h, w), dtype=np.float32)
    edge_y, edge_x = np.where(edgesL > 0)
    
    for y, x in zip(edge_y, edge_x):
        patchL = left_pad[y:y + block_size, x:x + block_size]
        best_cost = np.inf
        best_d = 0
        
        max_d_possible = min(max_disparity, x + 1)
        for d in range(max_d_possible):
            xr = x - d
            if edgesR[y, xr] == 0:
                continue
            patchR = right_pad[y:y + block_size, xr:xr + block_size]
            cost = np.sum(np.abs(patchL - patchR))
            if cost < best_cost:
                best_cost = cost
                best_d = d
                
        sparse_disp[y, x] = best_d
        
    elapsed = time.time() - start_time
    return edgesL, sparse_disp, elapsed

imgL = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
imgR = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

edgesL, sparse_disp, sparse_time = sparse_stereo_matching(imgL, imgR, block_size=11, max_disparity=32)

t0 = time.time()
stereo_sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=32, blockSize=5)
dense_disp = stereo_sgbm.compute(imgL, imgR).astype(np.float32) / 16.0
dense_time = time.time() - t0

print(f"Seyrek (Sparse) Stereo Suresi: {sparse_time:.4f} sn")
print(f"Yogun (Dense SGBM) Stereo Suresi: {dense_time:.4f} sn")

sparse_vis = cv2.normalize(sparse_disp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
dense_vis = cv2.normalize(dense_disp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(edgesL, cmap='gray')
axes[0].set_title("Canny Kenar Haritasi (Sol)")
axes[0].axis('off')

im1 = axes[1].imshow(sparse_vis, cmap='jet')
axes[1].set_title("Seyrek (Sparse) Fark Haritasi")
axes[1].axis('off')
plt.colorbar(im1, ax=axes[1], fraction=0.046)

im2 = axes[2].imshow(dense_vis, cmap='jet')
axes[2].set_title("Yogun (Dense) Fark Haritasi")
axes[2].axis('off')
plt.colorbar(im2, ax=axes[2], fraction=0.046)

plt.tight_layout()
plt.show()
