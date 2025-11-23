import torch
import cv2
from .models.custom_cnn import CustomCNN
from .models.vgg_finetune import vgg16_finetune
from .utils import crop_and_resize, to_tensor

def load_model(path, model_type='vgg', device='cpu'):
    """
    Load a model from the given path.
    Args:
        path (str): Path to the model weights.
        model_type (str): 'custom' or 'vgg' model.
        device (str): Device to load the model on.
    Returns:
        model: Loaded PyTorch model.
    """
    device = torch.device(device)
    
    # Initialize model architecture
    if model_type == 'custom':
        model = CustomCNN(num_classes=11, in_channels=3)
    else:
        model = vgg16_finetune(num_classes=11, pretrained=False)

    # Load model weights
    state = torch.load(path, map_location=device)
    if isinstance(state, dict):
        if 'state_dict' in state:
            model.load_state_dict(state['state_dict'])
        else:
            model.load_state_dict(state)
    else:
        model.load_state_dict(state)
    model.to(device).eval()
    return model

def classify_image(model, img_path, boxes, device='cpu', batch_size=128):
    """
    Classify cropped regions from an image using the given model.
    Args:
        model: PyTorch model for classification.
        img_path (str): Path to the image file.
        boxes (list): List of bounding boxes.
        device (str): Device for inference.
        batch_size (int): Batch size for inference.
    Returns:
        filtered (list): List of (box, (label, confidence)) for high-confidence predictions.
    """
    device = torch.device(device)
    img_bgr = cv2.imread(img_path)
    inputs = []
    kept_boxes = []

    # Crop and preprocess each box
    for b in boxes:
        roi = crop_and_resize(img_bgr, b, size=(64,64))
        t = to_tensor(roi, grayscale=False)
        inputs.append(t)
        kept_boxes.append(b)

    if not inputs:
        return []
    preds = []
    confs = []

    # Run inference in batches
    with torch.no_grad():
        for i in range(0, len(inputs), batch_size):
            batch = torch.stack(inputs[i:i+batch_size]).to(device)
            out = model(batch)
            prob = torch.softmax(out, dim=1).cpu().numpy()
            p = prob.argmax(axis=1)
            c = prob.max(axis=1)
            preds.extend(p.tolist()); confs.extend(c.tolist())

    results = list(zip(preds, confs))

    # Convert predictions to human-readable labels
    human_results = []
    for (p, c) in results:
        label = int(p) if p < 10 else 10
        human_label = label if label < 10 else 10
        human_results.append((human_label, float(c)))

    paired = list(zip(kept_boxes, human_results))
    paired_sorted = sorted(paired, key=lambda x: x[0][0])
    
    # Keep only high-confidence predictions
    filtered = [p for p in paired_sorted if p[1][1] > 0.7]
    return filtered
