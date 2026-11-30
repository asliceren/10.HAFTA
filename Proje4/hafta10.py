import cv2
import numpy as np
import matplotlib.pyplot as plt

def compute_cost_volume(imgL, imgR, block_size=5, max_disparity=32):
    left = imgL.astype(np.float32)
    right = imgR.astype(np.float32)
    h, w = left.shape
    half = block_size // 2

    left_pad = np.pad(left, half, mode='constant', constant_values=0)
    right_pad = np.pad(right, half, mode='constant', constant_values=0)

    cost_volume = np.zeros((h, w, max_disparity), dtype=np.float32)

    for d in range(max_disparity):
        if d == 0:
            shifted = right_pad
        else:
            shifted = np.zeros_like(right_pad)
            shifted[:, d:] = right_pad[:, :-d]

        abs_diff = np.abs(left_pad - shifted)
        sad = cv2.boxFilter(abs_diff, ddepth=-1, ksize=(block_size, block_size), normalize=False)
        cost_volume[:, :, d] = sad[half:half+h, half:half+w]

    return cost_volume

def aggregate_2d_axis(cost_vol, axis, reverse, P1, P2):
    vol = np.flip(cost_vol, axis=axis) if reverse else cost_vol.copy()
    agg = np.zeros_like(vol)
    
    if axis == 1:
        agg[:, 0, :] = vol[:, 0, :]
        steps = vol.shape[1]
        for x in range(1, steps):
            prev = agg[:, x - 1, :]
            min_prev = np.min(prev, axis=1, keepdims=True)
            c_same = prev
            c_minus = np.pad(prev[:, :-1], ((0, 0), (1, 0)), constant_values=np.inf) + P1
            c_plus = np.pad(prev[:, 1:], ((0, 0), (0, 1)), constant_values=np.inf) + P1
            c_jump = min_prev + P2
            best_prev = np.minimum(np.minimum(c_same, c_jump), np.minimum(c_minus, c_plus))
            agg[:, x, :] = vol[:, x, :] + best_prev - min_prev
    else:
        agg[0, :, :] = vol[0, :, :]
        steps = vol.shape[0]
        for y in range(1, steps):
            prev = agg[y - 1, :, :]
            min_prev = np.min(prev, axis=1, keepdims=True)
            c_same = prev
            c_minus = np.pad(prev[:, :-1], ((0, 0), (1, 0)), constant_values=np.inf) + P1
            c_plus = np.pad(prev[:, 1:], ((0, 0), (0, 1)), constant_values=np.inf) + P1
            c_jump = min_prev + P2
            best_prev = np.minimum(np.minimum(c_same, c_jump), np.minimum(c_minus, c_plus))
            agg[y, :, :] = vol[y, :, :] + best_prev - min_prev

    return np.flip(agg, axis=axis) if reverse else agg

def custom_sgbm(imgL, imgR, block_size=5, max_disparity=32, P1=100, P2=400):
    cost_vol = compute_cost_volume(imgL, imgR, block_size, max_disparity)
    total_cost = (
        aggregate_2d_axis(cost_vol, axis=1, reverse=False, P1=P1, P2=P2) +
        aggregate_2d_axis(cost_vol, axis=1, reverse=True, P1=P1, P2=P2) +
        aggregate_2d_axis(cost_vol, axis=0, reverse=False, P1=P1, P2=P2) +
        aggregate_2d_axis(cost_vol, axis=0, reverse=True, P1=P1, P2=P2)
    )
    return np.argmin(total_cost, axis=2).astype(np.float32)

imgL = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
imgR = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

if imgL is None or imgR is None:
    raise FileNotFoundError("Resimler bulunamadi! Dosya yolunu ve klasoru kontrol edin.")

disp_low_smooth = custom_sgbm(imgL, imgR, block_size=5, max_disparity=32, P1=10, P2=40)
disp_high_smooth = custom_sgbm(imgL, imgR, block_size=5, max_disparity=32, P1=200, P2=800)

vis_low = cv2.normalize(disp_low_smooth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
vis_high = cv2.normalize(disp_high_smooth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

im1 = axes[0].imshow(vis_low, cmap='jet')
axes[0].set_title("Dusuk Smoothness (P1=10, P2=40)")
axes[0].axis('off')
plt.colorbar(im1, ax=axes[0], fraction=0.046)

im2 = axes[1].imshow(vis_high, cmap='jet')
axes[1].set_title("Yuksek Smoothness (P1=200, P2=800)")
axes[1].axis('off')
plt.colorbar(im2, ax=axes[1], fraction=0.046)

plt.tight_layout()
plt.show()
plt.show()
