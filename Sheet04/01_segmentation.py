import numpy as np
import cv2
import matplotlib.pyplot as plt

np.set_printoptions(suppress=True)


def main():
    # 1) Load image (8‑bit, 3 bands: NIR, R, G)
    img_bgr = cv2.imread("Sheet04/data/img_mosaic.tif", cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError("Could not load image 'Sheet04/data/img_mosaic.tif'.")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = img_rgb.shape

    # Interpret bands: nir = R, red = G, green = B (false‑color)
    nir = img_rgb[:, :, 0].astype(np.float32)
    red = img_rgb[:, :, 1].astype(np.float32)
    green = img_rgb[:, :, 2].astype(np.float32)

    # 2) Build simple feature vector: NDVI + brightness
    eps = 1e-6
    ndvi = (nir - red) / (nir + red + eps)  # vegetation high, buildings low
    ndvi = (ndvi - ndvi.min()) / (ndvi.max() - ndvi.min() + eps)  # normalize to [0,1]

    brightness = (nir + red + green) / (3.0 * 255.0)  # [0,1]

    feat = np.stack([ndvi, brightness], axis=-1).reshape(-1, 2).astype(np.float32)

    # 3) K-means in feature space
    K = 3
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    _ret, labels, centers = cv2.kmeans(
        feat, K, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS
    )
    labels = labels.reshape(h, w)
    centers = centers.reshape(K, 2)  # [k, (ndvi, bright)]

    # 4) Choose building cluster: low NDVI, medium/high brightness
    ndvi_c = centers[:, 0]
    bright_c = centers[:, 1]

    # Penalize high NDVI (vegetation) and very dark clusters
    score = -ndvi_c + 0.5 * bright_c
    building_cluster = int(np.argmax(score))

    mask_kmeans = (labels == building_cluster).astype(np.uint8)

    # 5) Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    # Remove small dots
    mask_clean = cv2.morphologyEx(mask_kmeans, cv2.MORPH_OPEN, kernel, iterations=1)
    # Fill holes in buildings
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Optional: keep only largest connected components (buildings)
    num_labels, cc_labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_clean, connectivity=8
        )
    # remove very small regions
    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = 100  # you can tune this
    keep = np.where(areas >= min_area)[0] + 1
    final_mask = np.isin(cc_labels, keep).astype(np.uint8)

    # 6) Edges (for visualization only, from assignment 04)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 160)

    # 7) Show result
    fig, axs = plt.subplots(2, 3, figsize=(12, 8))

    axs[0, 0].imshow(img_rgb)
    axs[0, 0].set_title("Original")
    axs[0, 0].axis("off")

    axs[0, 1].imshow(ndvi, cmap="viridis")
    axs[0, 1].set_title("NDVI")
    axs[0, 1].axis("off")

    axs[0, 2].imshow(labels, cmap="nipy_spectral")
    axs[0, 2].set_title("K-means labels")
    axs[0, 2].axis("off")

    axs[1, 0].imshow(mask_kmeans, cmap="gray")
    axs[1, 0].set_title("Raw building cluster")
    axs[1, 0].axis("off")

    axs[1, 1].imshow(final_mask, cmap="gray")
    axs[1, 1].set_title("Cleaned building mask")
    axs[1, 1].axis("off")

    masked = img_rgb.copy()
    masked[final_mask == 0] = 0
    axs[1, 2].imshow(masked)
    axs[1, 2].set_title("Initial segmentation (Fig.1a-like)")
    axs[1, 2].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()