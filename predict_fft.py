import sys
import os
import time
import numpy as np
import cv2

def predict_fft(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        sys.exit(1)

    start_time = time.time()
    
    # 1. Read image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Could not read image.")
        sys.exit(1)

    # 2. Resize to speed up and normalize size
    img = cv2.resize(img, (256, 256))
    
    # 3. Compute 2D Fast Fourier Transform
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    
    # Calculate magnitude spectrum
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
    
    # 4. Mask out the low frequencies (center of the image)
    rows, cols = img.shape
    crow, ccol = rows//2 , cols//2
    mask_radius = 20
    
    # Create circular mask
    y, x = np.ogrid[-crow:rows-crow, -ccol:cols-ccol]
    mask = x*x + y*y <= mask_radius*mask_radius
    
    magnitude_spectrum[mask] = 0
    
    # 5. Calculate energy in high frequencies
    # Moiré patterns cause significant high frequency spikes.
    # We find the 99th percentile of high frequency magnitudes to detect sharp peaks
    high_freq_peaks = np.percentile(magnitude_spectrum, 99.9)
    
    # 6. Heuristic scoring
    # These thresholds are derived heuristically and may need tuning based on the specific camera
    # A perfectly smooth real image will have lower high_freq_peaks
    # A screen photo will have higher high_freq_peaks due to the pixel grid (Moiré)
    
    # Normalize to [0, 1] range (rough heuristic mapping)
    min_val = 150.0 # typical real photo max peak
    max_val = 220.0 # typical screen photo max peak
    
    score = (high_freq_peaks - min_val) / (max_val - min_val)
    score = max(0.0, min(1.0, score)) # clamp to [0, 1]
    
    latency = (time.time() - start_time) * 1000
    print(f"{score:.2f}")
    # print(f"Latency: {latency:.2f} ms")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_fft.py <path_to_image>")
        sys.exit(1)
        
    predict_fft(sys.argv[1])
