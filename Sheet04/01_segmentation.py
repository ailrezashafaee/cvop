import numpy as np
import cv2
import matplotlib.pyplot as plt

np.set_printoptions(suppress=True)


def fill_holes(mask):
    """Fill holes enclosed by the mask using flood fill from edges."""
    h, w = mask.shape
    # Pad to ensure flood fill can reach all background
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = mask
    # Flood fill from top-left corner (background)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 255)
    # Invert to get holes
    inv_flood = cv2.bitwise_not(flood[1:-1, 1:-1])
    # Combine original mask with filled holes
    return mask | (inv_flood > 0).astype(np.uint8)


def main():
    # 1) Load image (8-bit, 3 bands: NIR, R, G)
    img_bgr = cv2.imread("Sheet04/data/img_mosaic.tif", cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError("Could not load image 'Sheet04/data/img_mosaic.tif'.")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = img_rgb.shape

    # Interpret bands: nir = R, red = G, green = B (false-color)
    nir = img_rgb[:, :, 0].astype(np.float32)
    red = img_rgb[:, :, 1].astype(np.float32)
    green = img_rgb[:, :, 2].astype(np.float32)

    # 2) Build feature vector: NDVI + red/green ratio
    eps = 1e-6

    # NDVI: plants have high NIR, low red -> high NDVI
    ndvi = (nir - red) / (nir + red + eps)
    ndvi_norm = (ndvi - ndvi.min()) / (ndvi.max() - ndvi.min() + eps)  # normalize to [0,1]

    # Red/Green ratio: plants absorb red, reflect green -> low ratio
    red_green_ratio = red / (green + eps)
    rg_norm = (red_green_ratio - red_green_ratio.min()) / (red_green_ratio.max() - red_green_ratio.min() + eps)

    feat = np.stack([ndvi_norm, rg_norm], axis=-1).reshape(-1, 2).astype(np.float32)

    # 3) K-means with K=4 for finer vegetation/building/road/shadow separation
    K = 4
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    _ret, labels, centers = cv2.kmeans(
        feat, K, None, criteria, 10, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.reshape(h, w)
    centers = centers.reshape(K, 2)  # [k, (ndvi, rg_ratio)]

    # 4) Choose building cluster: LOW ndvi (not vegetation), HIGH red/green (buildings)
    ndvi_c = centers[:, 0]
    rg_c = centers[:, 1]

    print(f"Cluster centers (NDVI, R/G ratio):")
    for i in range(K):
        print(f"  Cluster {i}: NDVI={ndvi_c[i]:.3f}, RG={rg_c[i]:.3f}")

    # Among non-vegetation clusters (NDVI < 0.65), choose the one with HIGHEST red/green ratio
    # Buildings typically have higher RG ratio than roads
    non_veg_mask = ndvi_c < 0.65
    if not np.any(non_veg_mask):
        # Fallback: use lowest NDVI cluster
        building_cluster = int(np.argmin(ndvi_c))
    else:
        # Set vegetation clusters' score to -inf
        rg_scores = np.where(non_veg_mask, rg_c, -np.inf)
        building_cluster = int(np.argmax(rg_scores))

    print(f"Selected building cluster: {building_cluster}")
    mask_kmeans = (labels == building_cluster).astype(np.uint8)

    # 5) Use Canny edges to help define boundaries
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    # 6) Moderate morphological opening to break thin connections
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask_opened = cv2.morphologyEx(mask_kmeans, cv2.MORPH_OPEN, kernel_open, iterations=1)

    # Use edges to further separate connected regions (less aggressive)
    edges_dilated = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    mask_edge_cut = mask_opened.copy()
    mask_edge_cut[edges_dilated > 0] = 0

    # 7) Recover building shapes with closing
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    mask_recovered = cv2.morphologyEx(mask_edge_cut, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # Fill holes enclosed by the mask
    mask_filled = fill_holes(mask_recovered)

    # Dilate back to recover lost building edges
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_dilated = cv2.dilate(mask_filled, kernel_dilate)

    # Stay within original building mask
    mask_recovered = cv2.bitwise_and(mask_dilated, mask_kmeans)

    # 8) Filter connected components
    num_labels, cc_labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_recovered, connectivity=8
    )
    final_mask = np.zeros_like(mask_recovered)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 200:  # Minimum building size
            continue

        component = (cc_labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        cnt = contours[0]
        perimeter = cv2.arcLength(cnt, True)
        if perimeter < 1:
            continue

        compactness = 4 * np.pi * area / (perimeter ** 2)

        if len(cnt) >= 5:
            rect = cv2.minAreaRect(cnt)
            w_r, h_r = rect[1]
            aspect = max(w_r, h_r) / (min(w_r, h_r) + 1e-6)
        else:
            x, y, w_b, h_b = cv2.boundingRect(cnt)
            aspect = max(w_b, h_b) / (min(w_b, h_b) + 1e-6)

        # Reject road-like shapes: elongated OR very low compactness
        is_road = (compactness < 0.15 and aspect > 4) or aspect > 8

        if not is_road:
            final_mask[cc_labels == i] = 1

    # 9) Show result
    fig, axs = plt.subplots(2, 4, figsize=(16, 8))

    axs[0, 0].imshow(img_rgb)
    axs[0, 0].set_title("Original")
    axs[0, 0].axis("off")

    axs[0, 1].imshow(ndvi_norm, cmap="viridis")
    axs[0, 1].set_title("NDVI (normalized)")
    axs[0, 1].axis("off")

    axs[0, 2].imshow(rg_norm, cmap="hot")
    axs[0, 2].set_title("Red/Green ratio")
    axs[0, 2].axis("off")

    axs[0, 3].imshow(labels, cmap="nipy_spectral")
    axs[0, 3].set_title(f"K-means labels (K={K})")
    axs[0, 3].axis("off")

    axs[1, 0].imshow(mask_kmeans, cmap="gray")
    axs[1, 0].set_title("Raw building cluster")
    axs[1, 0].axis("off")

    axs[1, 1].imshow(edges, cmap="gray")
    axs[1, 1].set_title("Canny edges")
    axs[1, 1].axis("off")

    axs[1, 2].imshow(final_mask, cmap="gray")
    axs[1, 2].set_title("Cleaned building mask")
    axs[1, 2].axis("off")

    masked = img_rgb.copy()
    masked[final_mask == 0] = 0
    axs[1, 3].imshow(masked)
    axs[1, 3].set_title("Final segmentation")
    axs[1, 3].axis("off")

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