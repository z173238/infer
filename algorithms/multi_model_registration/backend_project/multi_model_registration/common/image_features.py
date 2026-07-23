import cv2
import numpy as np


def _to_float_gray(img_np):
    if img_np.ndim == 3:
        if img_np.shape[0] == 3:
            img_np = np.mean(img_np, axis=0)
        elif img_np.shape[0] == 1:
            img_np = img_np[0]

    img = img_np.astype(np.float32)
    if img.size > 0 and np.nanmax(img) > 2.0:
        img = img / 255.0
    return img


def compute_structure_confidence_map(img_np, blur_ksize=5, eps=1e-6, gradient_operator="sobel"):
    img = _to_float_gray(img_np)
    if img.size == 0:
        return img

    if str(gradient_operator).lower() == "scharr":
        gx = cv2.Scharr(img, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(img, cv2.CV_32F, 0, 1)
    else:
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)

    ixx = gx * gx
    iyy = gy * gy
    ixy = gx * gy

    if blur_ksize and blur_ksize > 1:
        if blur_ksize % 2 == 0:
            blur_ksize += 1
        ixx = cv2.GaussianBlur(ixx, (blur_ksize, blur_ksize), 0)
        iyy = cv2.GaussianBlur(iyy, (blur_ksize, blur_ksize), 0)
        ixy = cv2.GaussianBlur(ixy, (blur_ksize, blur_ksize), 0)

    trace = ixx + iyy
    diff = ixx - iyy
    lambda_min = 0.5 * (trace - np.sqrt(diff * diff + 4.0 * ixy * ixy + eps))
    lambda_min = np.maximum(lambda_min, 0.0)

    p95 = np.percentile(lambda_min, 95)
    if p95 <= eps:
        return np.zeros_like(lambda_min, dtype=np.float32)

    return np.clip(lambda_min / (p95 + eps), 0.0, 1.0).astype(np.float32)


def build_eval_feature(img_np, method="STRUCTURE_GRAD", blur_ksize=5, eps=1e-6):
    method = str(method).upper()
    img = _to_float_gray(img_np)
    if img.size == 0:
        return img

    if method == "GRAD_MAG":
        dx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(dx, dy).astype(np.float32)

    gx = cv2.Scharr(img, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(img, cv2.CV_32F, 0, 1)
    grad = np.log1p(cv2.magnitude(gx, gy))

    structure = compute_structure_confidence_map(
        img,
        blur_ksize=blur_ksize,
        eps=eps,
        gradient_operator="scharr",
    )
    feat = grad * (0.25 + 0.75 * structure)

    p95 = np.percentile(feat, 95)
    if p95 <= eps:
        return np.zeros_like(feat, dtype=np.float32)

    feat = feat / (p95 + eps)
    return np.clip(feat, 0.0, 1.0).astype(np.float32)


def eval_patch_quality(img_np, blur_ksize=5):
    structure = compute_structure_confidence_map(img_np, blur_ksize=blur_ksize, gradient_operator="scharr")
    if structure.size == 0:
        return 0.0
    return float(np.percentile(structure, 90))
