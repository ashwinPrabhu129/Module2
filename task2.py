import cv2
import numpy as np
from matplotlib import pyplot as plt

# --- Restoration Settings ---
TARGET_IMG = 'dataset/task2.jpeg'
BLUR_KSIZE = 21
BLUR_SIGMA = 5
NOISE_RATIO = 0.005 

def deblur_channel(pixel_data, k_size, sigma_val):
    """
    Applies Wiener Deconvolution to a single image channel.
    """
    # 1. Float conversion for precision
    data_f = pixel_data.astype(np.float32)

    # 2. Construct Gaussian Point Spread Function (PSF)
    gauss_1d = cv2.getGaussianKernel(k_size, sigma_val)
    psf_2d = np.outer(gauss_1d, gauss_1d)

    # 3. Create padded PSF wrapper
    psf_pad = np.zeros_like(data_f)
    ph, pw = psf_2d.shape
    psf_pad[:ph, :pw] = psf_2d

    # 4. Fourier Transforms
    F_image = np.fft.fft2(data_f)
    F_psf = np.fft.fft2(psf_pad)

    # 5. Wiener Filter Calculation
    # Formula: F_hat = G * (H*) / (|H|^2 + K)
    psf_conj = np.conj(F_psf)
    upper_term = F_image * psf_conj
    lower_term = (np.abs(F_psf) ** 2) + NOISE_RATIO
    
    restored_freq = upper_term / lower_term
    
    # 6. Inverse FFT to Spatial Domain
    spatial_res = np.abs(np.fft.ifft2(restored_freq))

    # 7. Post-processing (Clip & Normalize)
    upper_limit = np.percentile(spatial_res, 99)
    lower_limit = np.min(spatial_res)
    spatial_res = np.clip(spatial_res, lower_limit, upper_limit)
    spatial_res = cv2.normalize(spatial_res, None, 0, 255, cv2.NORM_MINMAX)

    # 8. Type casting and Edge Enhancement
    final_uint8 = spatial_res.astype(np.uint8)
    
    edge_kernel = np.array([[-1, -1, -1], 
                            [-1,  9, -1], 
                            [-1, -1, -1]])
    
    sharpened = cv2.filter2D(final_uint8, -1, edge_kernel)
    
    return sharpened

# Main Execution Flow
raw_img = cv2.imread(TARGET_IMG)
if raw_img is None:
    print(f"[Error] Unable to access file: {TARGET_IMG}")
    exit()

# Convert BGR to RGB for Matplotlib
rgb_source = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)

# Simulate degradation
simulated_blur = cv2.GaussianBlur(rgb_source, (BLUR_KSIZE, BLUR_KSIZE), BLUR_SIGMA)

# Reconstruct per channel
reconstructed_layers = []
for idx in range(3):
    channel_fixed = deblur_channel(simulated_blur[:,:,idx], BLUR_KSIZE, BLUR_SIGMA)
    reconstructed_layers.append(channel_fixed)

# Merge channels
final_restoration = np.stack(reconstructed_layers, axis=2)

# Slight contrast boost
final_restoration = cv2.convertScaleAbs(final_restoration, alpha=1.2, beta=-10)

# Visualization
plt.figure(figsize=(18, 7))

plt.subplot(1, 3, 1)
plt.imshow(rgb_source)
plt.title("Source Input")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(simulated_blur)
plt.title(f"Degraded (Gaussian s={BLUR_SIGMA})")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(final_restoration)
plt.title("Recovered Output")
plt.axis('off')

plt.tight_layout()
plt.show()