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
    # remove very small regions and filter roads by shape
    final_mask = np.zeros_like(mask_clean)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 100:
            continue

        # Get contour for shape analysis
        component = (cc_labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        cnt = contours[0]
        perimeter = cv2.arcLength(cnt, True)
        if perimeter < 1:
            continue

        # Compactness: circle=1, elongated shapes < 0.1
        compactness = 4 * np.pi * area / (perimeter ** 2)

        # Aspect ratio from min area rect
        if len(cnt) >= 5:
            rect = cv2.minAreaRect(cnt)
            w_r, h_r = rect[1]
            aspect = max(w_r, h_r) / (min(w_r, h_r) + 1e-6)
        else:
            x, y, w_b, h_b = cv2.boundingRect(cnt)
            aspect = max(w_b, h_b) / (min(w_b, h_b) + 1e-6)

        # Keep buildings: compact and not too elongated
        # Roads: very low compactness AND very high aspect ratio
        is_building = compactness > 0.08 or (compactness > 0.04 and aspect < 8)

        if is_building:
            final_mask[cc_labels == i] = 1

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
    plt.savefig("Sheet04/data/segmentation_result.png", dpi=150)
    plt.show()

    # Save mask
    cv2.imwrite("Sheet04/data/img_mosaic_initial.tif", final_mask * 255)
    print(f"Saved mask to Sheet04/data/img_mosaic_initial.tif")

    # Check metrics against ground truth
    gt = cv2.imread("Sheet04/data/img_mosaic_label.tif", cv2.IMREAD_GRAYSCALE)
    if gt is not None:
        gt_bin = (gt > 0).astype(np.uint8)
        mask_bin = final_mask

        intersection = np.logical_and(mask_bin, gt_bin).sum()
        union = np.logical_or(mask_bin, gt_bin).sum()
        iou = intersection / union if union > 0 else 0

        tp = intersection
        fp = mask_bin.sum() - tp
        fn = gt_bin.sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        print(f"IoU: {iou*100:.1f}%, Precision: {precision*100:.1f}%, Recall: {recall*100:.1f}%")


if __name__ == "__main__":
    main()