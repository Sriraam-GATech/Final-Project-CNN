import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

def crop_and_resize(img, bbox, size=(64, 64), pad=0.15):
    """
    Crops an image to the bounding box with optional padding and resizes to the given size.

    Args:
        img (np.ndarray): Input image.
        bbox (tuple): Bounding box (x1, y1, x2, y2).
        size (tuple): Output size (width, height).
        pad (float): Padding ratio.

    Returns:
        np.ndarray: Cropped and resized image.
    """
    x1, y1, x2, y2 = bbox
    h = max(1, y2 - y1)
    w = max(1, x2 - x1)
    cx = x1 + w / 2
    cy = y1 + h / 2
    size_max = max(w, h)
    pad_size = int(size_max * (1 + pad))
    x1n = int(cx - pad_size / 2)
    y1n = int(cy - pad_size / 2)
    x2n = x1n + pad_size
    y2n = y1n + pad_size
    H, W = img.shape[:2]
    x1n = max(0, x1n)
    y1n = max(0, y1n)
    x2n = min(W, x2n)
    y2n = min(H, y2n)
    crop = img[y1n:y2n, x1n:x2n]

    if crop.size == 0:
        # Return blank image if crop is empty
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)
    
    resized = cv2.resize(crop, size)
    return resized

def to_tensor(img, grayscale=False):
    """
    Converts an image to a PyTorch tensor.

    Args:
        img (np.ndarray): Input image.
        grayscale (bool): Convert to grayscale if True.

    Returns:
        torch.Tensor: Image tensor.
    """
    arr = img.astype('float32') / 255.0
    if grayscale:
        if arr.ndim == 3:
            # Convert to grayscale if image is color
            arr = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype('float32') / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0)
    else:
        if arr.ndim == 2:
            # Convert grayscale to BGR
            arr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        # Convert BGR to RGB
        arr = cv2.cvtColor((arr * 255).astype('uint8'), cv2.COLOR_BGR2RGB).astype('float32') / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)

    return tensor

def draw_boxes_on_image(img_path, boxes_and_preds, preds=None, out_path="out.png"):
    """
    Draws bounding boxes and labels on an image and saves the result.

    Args:
        img_path (str): Path to input image.
        boxes_and_preds (list): List of boxes or (box, (label, conf)) pairs.
        preds (list, optional): List of (label, conf) pairs (old signature).
        out_path (str): Path to save output image.

    Returns:
        None
    """
    # Handle two calling signatures:
    # 1) draw_boxes_on_image(img_path, boxes, preds, out_path)
    # 2) draw_boxes_on_image(img_path, paired_list, out_path=...)
    img = cv2.imread(img_path)

    if img is None:
        raise FileNotFoundError(img_path)
    if preds is None and isinstance(boxes_and_preds, list) and boxes_and_preds and isinstance(boxes_and_preds[0], tuple) and len(boxes_and_preds[0]) == 2:
        # boxes_and_preds is paired list: [(box, (label, conf)), ...]
        paired = boxes_and_preds
    else:
        # old style
        paired = list(zip(boxes_and_preds, preds))

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for box, (label, conf) in paired:
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        text = f"{label}:{conf:.2f}"
        draw.text((x1, max(0, y1 - 14)), text, fill="yellow", font=font)
        
    pil.save(out_path)
