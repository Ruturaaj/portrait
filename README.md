# Selective Portrait Stylizer

A Python-based image processing tool to create artistic portraits by enhancing the main subject, stylizing the background, and adding smooth edge outlines. The result is a visually striking "selective color pop" effect with a natural, professional finish.

---

## Features

- **Subject Enhancement:** Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to brighten and enhance colors of the main subject.
- **Mask Refinement:** Automatically detects and isolates the main subject using morphological operations and Gaussian smoothing.
- **Stylized Subject:** Smooth and vibrant subject via bilateral filtering.
- **Background Stylization:** Background is desaturated and heavily blurred for strong subject separation.
- **Edge Detection:** Adds subtle edges around the subject for better outline visibility.
- **Montage Preview:** Displays a comparison of the original image, mask overlay, enhanced image, and final stylized result.

---

## Requirements

- Python 3.8+
- OpenCV (`opencv-python`)
- NumPy

Install dependencies via pip:

project\stylized_result.jpg
```bash
pip install opencv-python numpy


