from multi_model_registration.common.image_features import compute_structure_confidence_map as _compute_structure_confidence_map

def compute_structure_confidence_map(img_np, blur_ksize=5, eps=1e-6):
    return _compute_structure_confidence_map(
        img_np,
        blur_ksize=blur_ksize,
        eps=eps,
        gradient_operator="sobel"
    )
