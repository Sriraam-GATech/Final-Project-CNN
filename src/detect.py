import cv2
import numpy as np

def nms(boxes, scores, iou_thresh=0.4):
    if len(boxes) == 0:
        return []
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    x1 = boxes[:,0]; y1 = boxes[:,1]; x2 = boxes[:,2]; y2 = boxes[:,3]
    areas = (x2-x1+1)*(y2-y1+1)
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]

    return keep

def mser_regions(img_gray, min_area=50, max_area=5000):
    # Create MSER detector
    mser = cv2.MSER_create()
    mser.setMinArea(min_area)
    mser.setMaxArea(max_area)

    regions, _ = mser.detectRegions(img_gray)
    boxes = []

    for r in regions:
        x, y, w, h = cv2.boundingRect(np.array(r))
        boxes.append((x, y, x+w, y+h))

    return boxes

def sliding_window_pyramid(img_gray, win_size=(64,64), scales=(1.0, 0.8, 0.6), step_ratio=0.5, edge_thresh=0.08):
    boxes = []
    H0, W0 = img_gray.shape[:2]

    for s in scales:
        H = int(H0*s); W = int(W0*s)
        if H < win_size[1] or W < win_size[0]:
            continue
        img_s = cv2.resize(img_gray, (W, H))
        edges = cv2.Canny(img_s, 100, 200)
        stride_x = max(1, int(win_size[0]*step_ratio))
        stride_y = max(1, int(win_size[1]*step_ratio))
        for y in range(0, H - win_size[1] + 1, stride_y):
            for x in range(0, W - win_size[0] + 1, stride_x):
                ewin = edges[y:y+win_size[1], x:x+win_size[0]]
                density = ewin.sum() / (255.0 * win_size[0] * win_size[1])
                if density > edge_thresh:
                    x0 = int(x / s); y0 = int(y / s)
                    x1 = int((x+win_size[0]) / s); y1 = int((y+win_size[1]) / s)
                    boxes.append((x0, y0, x1, y1))
                    
    return boxes

def detect_regions(img_path, use_sliding=False):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)

    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- MSER only ---
    boxes = mser_regions(img_gray)

    if use_sliding:
        boxes += sliding_window_pyramid(img_gray)

    filtered = []
    scores = []

    # --- FILTERING ---
    for (x1, y1, x2, y2) in boxes:
        w = x2 - x1
        h = y2 - y1
        if w <= 20 or h <= 20: continue
        if w >= 150 or h >= 150: continue
        
        ar = w / float(h)
        if ar < 0.3 or ar > 3.0: continue

        score = w * h
        filtered.append((x1, y1, x2, y2))
        scores.append(score)

    # --- STRONG NMS ---
    keep_idx = nms(filtered, scores, iou_thresh=0.1)
    kept = [filtered[i] for i in keep_idx]

    return kept
