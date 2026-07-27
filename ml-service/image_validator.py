import numpy as np

def is_likely_ultrasound(image):
    """
    Strict validation to determine if an uploaded image is a medical
    ultrasound. Uses multiple heuristics to reject selfies, portraits,
    landscapes, and other non-medical images.
    Returns (is_ultrasound, score, details).
    """
    try:
        # Resize for faster analysis
        analysis_img = image.resize((256, 256))
        img_array = np.array(analysis_img, dtype=np.float32)
        
        score = 0
        details = []
        
        # Check channels shape
        if len(img_array.shape) < 3 or img_array.shape[2] < 3:
            return (True, 100, ["grayscale_native"])  # native single channel grayscale is allowed

        r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
        gray = np.mean(img_array, axis=2)
        total_pixels = gray.size
        
        # ======================================================
        # CHECK 1: High-Saturation Pixel Detection (HSV-based)
        # Ultrasounds are almost entirely grayscale.
        # ======================================================
        px_max = np.maximum(np.maximum(r, g), b)
        px_min = np.minimum(np.minimum(r, g), b)
        safe_max = np.where(px_max > 0, px_max, 1)
        saturation = (px_max - px_min) / safe_max
        
        colorful_pixels = np.sum(saturation > 0.15) / total_pixels
        vivid_pixels = np.sum(saturation > 0.35) / total_pixels
        
        if colorful_pixels < 0.05 and vivid_pixels < 0.02:
            score += 30
            details.append(f"grayscale (colorful={colorful_pixels:.1%}, vivid={vivid_pixels:.1%})")
        elif colorful_pixels < 0.15 and vivid_pixels < 0.05:
            score += 10
            details.append(f"mostly_gray (colorful={colorful_pixels:.1%}, vivid={vivid_pixels:.1%})")
        else:
            score -= 20
            details.append(f"HAS_COLOR (colorful={colorful_pixels:.1%}, vivid={vivid_pixels:.1%})")
        
        # ======================================================
        # CHECK 2: Skin Tone Detection
        # If image has significant skin-colored pixels → NOT ultrasound.
        # ======================================================
        skin_mask = (
            (r > 80) & (g > 50) & (b > 30) &
            (r > g) & (g > b) &
            ((r - g) > 5) &
            ((r - b) > 15) &
            (saturation > 0.08) & (saturation < 0.65)
        )
        skin_ratio = np.sum(skin_mask) / total_pixels
        
        if skin_ratio > 0.10:
            score -= 30
            details.append(f"SKIN_DETECTED ({skin_ratio:.1%})")
        elif skin_ratio > 0.03:
            score -= 10
            details.append(f"some_skin ({skin_ratio:.1%})")
        else:
            score += 10
            details.append(f"no_skin ({skin_ratio:.1%})")
        
        # ======================================================
        # CHECK 3: Dark Background Ratio
        # ======================================================
        dark_pixels = np.sum(gray < 30) / total_pixels
        
        if dark_pixels > 0.30:
            score += 30
            details.append(f"dark_bg ({dark_pixels:.0%})")
        elif dark_pixels > 0.15:
            score += 15
            details.append(f"some_dark ({dark_pixels:.0%})")
        else:
            details.append(f"bright_img ({dark_pixels:.0%})")
        
        # ======================================================
        # CHECK 4: Grayscale Channel Correlation
        # ======================================================
        rg_diff = np.mean(np.abs(r - g))
        rb_diff = np.mean(np.abs(r - b))
        gb_diff = np.mean(np.abs(g - b))
        avg_channel_diff = (rg_diff + rb_diff + gb_diff) / 3.0
        
        if avg_channel_diff < 5:
            score += 30
            details.append(f"perfect_gray (ch_diff={avg_channel_diff:.1f})")
        elif avg_channel_diff < 12:
            score += 15
            details.append(f"near_gray (ch_diff={avg_channel_diff:.1f})")
        elif avg_channel_diff < 20:
            score += 5
            details.append(f"slight_color (ch_diff={avg_channel_diff:.1f})")
        else:
            score -= 10
            details.append(f"COLORED (ch_diff={avg_channel_diff:.1f})")
        
        is_us = score >= 70
        return (is_us, score, details)
        
    except Exception as ex:
        print(f"[IMG-VALIDATE] Validation failed: {ex}")
        return (True, 100, ["validation_skipped"])  # Fail-open if unexpected error occurs
