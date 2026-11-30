import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Dosyalari dogrudan ayni klasorden oku
imgL = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
imgR = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

# 2. StereoBM ile Fark Haritasi (Disparity Map)
stereo_bm = cv2.StereoBM_create(numDisparities=32, blockSize=15)
disparity_bm = stereo_bm.compute(imgL, imgR).astype(np.float32) / 16.0

# 3. StereoSGBM ile Fark Haritasi (Disparity Map)
window_size = 5
stereo_sgbm = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=32,
    blockSize=window_size,
    P1=8 * 3 * window_size**2,
    P2=32 * 3 * window_size**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32
)
disparity_sgbm = stereo_sgbm.compute(imgL, imgR).astype(np.float32) / 16.0

# Gorsellestirme icin 0-255 araligina normalize et
disp_bm_vis = cv2.normalize(disparity_bm, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
disp_sgbm_vis = cv2.normalize(disparity_sgbm, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

# Sonuclari cizdir
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].imshow(imgL, cmap='gray')
axes[0, 0].set_title("1. Resim (Sol - col1)")
axes[0, 0].axis('off')

axes[0, 1].imshow(imgR, cmap='gray')
axes[0, 1].set_title("3. Resim (Sag - col3)")
axes[0, 1].axis('off')

im1 = axes[1, 0].imshow(disp_bm_vis, cmap='jet')
axes[1, 0].set_title("StereoBM Fark Haritasi")
axes[1, 0].axis('off')
plt.colorbar(im1, ax=axes[1, 0], fraction=0.046)

im2 = axes[1, 1].imshow(disp_sgbm_vis, cmap='jet')
axes[1, 1].set_title("StereoSGBM Fark Haritasi")
axes[1, 1].axis('off')
plt.colorbar(im2, ax=axes[1, 1], fraction=0.046)

plt.tight_layout()
plt.show()
