import cv2
import numpy as np
from sklearn.cluster import KMeans

def kmeans_segmentation(image, k=2):
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixels = img_rgb.reshape((-1, 3))

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(pixels)
    labels = kmeans.labels_
    centers = kmeans.cluster_centers_

    segmented_img = centers[labels].reshape(img_rgb.shape).astype(np.uint8)

    # --- Tìm cụm nền (có diện tích lớn nhất) ---
    counts = np.bincount(labels)
    bg_cluster = np.argmax(counts)

    # --- Tạo mask đối tượng ---
    mask = np.where(labels == bg_cluster, 0, 255).astype(np.uint8)
    binary_mask = mask.reshape(img_rgb.shape[:2])

    # --- Làm sạch mask ---
    kernel = np.ones((5, 5), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    # --- Giữ lại contour lớn nhất (đối tượng chính) ---
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(binary_mask)
        cv2.drawContours(mask, [largest], -1, 255, -1)
        binary_mask = mask

    # --- Tạo ảnh đối tượng ---
    object_only = cv2.bitwise_and(image, image, mask=binary_mask)

    # --- Tạo viền đối tượng ---
    outlined = image.copy()
    cv2.drawContours(outlined, [largest], -1, (0, 255, 0), 2)

    return segmented_img, binary_mask, object_only, outlined
