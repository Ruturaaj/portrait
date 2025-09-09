import cv2
import numpy as np

# Read image from user
def read_img():
    path = input("Enter image path (jpg, png, jpeg): ")
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Image not found or unable to read.")
    return img

# Enhance image
def clahe_bgr(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

# Create subject mask
def create_sub_mask(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No contours found in the image.")
    largest = max(contours, key=cv2.contourArea)

    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)

    # Refine mask edges
    mask = cv2.GaussianBlur(mask, (15, 15), 7)
    return mask

# Stylize subject (smooth & vibrant)
def stylize_subject(img, mask):
    subject = cv2.bitwise_and(img, img, mask=mask)
    return cv2.bilateralFilter(subject, d=9, sigmaColor=75, sigmaSpace=75)

# Stylize background (desaturated + blurred)
def stylize_background(img, mask):
    bg_mask = cv2.bitwise_not(mask)
    background = cv2.bitwise_and(img, img, mask=bg_mask)

    gray_bg = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    gray_bg = cv2.cvtColor(gray_bg, cv2.COLOR_GRAY2BGR)

    bg_blurred = cv2.GaussianBlur(gray_bg, (45, 45), 0)
    return bg_blurred

# Detect edges
def detect_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    edges = cv2.GaussianBlur(edges, (5, 5), 0)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

# Blend subject + background + edges
def blend_images(subject, background, edges, mask):
    mask_3ch = cv2.merge([mask, mask, mask]) / 255.0
    combined = (subject * mask_3ch + background * (1 - mask_3ch)).astype(np.uint8)
    final = cv2.addWeighted(combined, 0.9, edges, 0.3, 0)
    return final

# Create montage
def create_portrait(original, mask, enhanced, final):
    overlay = original.copy()
    color_mask = np.zeros_like(original)
    color_mask[:] = (0, 0, 255)  # Red highlight (BGR)

    # Blend overlay only where mask > 128
    mask_3ch = cv2.merge([mask, mask, mask]) / 255.0
    mask_preview = (original * (1 - mask_3ch) + color_mask * mask_3ch * 0.6 + original * mask_3ch * 0.4).astype(np.uint8)

    return np.hstack((original, mask_preview, enhanced, final))

# ===== Main =====
if __name__ == "__main__":
    img = read_img()
    enhanced_img = clahe_bgr(img)
    mask = create_sub_mask(enhanced_img)
    subject = stylize_subject(enhanced_img, mask)
    background = stylize_background(enhanced_img, mask)
    edges = detect_edges(enhanced_img)
    final_img = blend_images(subject, background, edges, mask)
    portrait = create_portrait(img, mask, enhanced_img, final_img)

    cv2.imshow("Selective Stylizer", portrait)
    cv2.imwrite("stylized_result.jpg", portrait)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
