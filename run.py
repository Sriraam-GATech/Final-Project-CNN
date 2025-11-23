import os
import argparse
from src.classify import load_model, classify_image
from src.detect import detect_regions
from src.utils import draw_boxes_on_image
from PIL import Image

# Output directory for graded images
OUT_DIR = "graded_images"
os.makedirs(OUT_DIR, exist_ok=True)

def find_demo_images(folder="data/demo_images"):
    """
    Finds up to 5 demo images in the specified folder.
    Returns a list of image file paths.
    """
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    if not os.path.isdir(folder):
        return []
    files = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(exts)]
    return files[:5]

def main():
    # Argument parser setup
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None, help="path to checkpoint (overrides default)")
    parser.add_argument("--model", choices=["vgg", "custom"], default="vgg", help="which model to use if checkpoint not specified")
    parser.add_argument("--device", default=None, help="cpu or cuda")
    args = parser.parse_args()

    # Determine device (cpu/cuda)
    device = args.device or ("cuda" if __import__('torch').cuda.is_available() else "cpu")

    # Determine checkpoint path
    ckpt = args.checkpoint
    if ckpt is None:
        ckpt = os.path.join("checkpoints", "vgg16_finetuned.pth" if args.model == "vgg" else "custom_cnn.pth")
    if not os.path.exists(ckpt):
        print(f"Warning: checkpoint not found at {ckpt}. run.py will still create placeholder outputs.")
    else:
        print(f"Using checkpoint: {ckpt}")

    # Load model if checkpoint exists
    model = None
    if os.path.exists(ckpt):
        model = load_model(ckpt, model_type=args.model, device=device)

    # Find demo images
    demo_images = find_demo_images()

    # Ensure 5 outputs (graded images)
    for i in range(1, 6):
        out_path = os.path.join(OUT_DIR, f"{i}.png")
        if i <= len(demo_images) and model is not None:
            # Process image with model
            img_path = demo_images[i - 1]
            print(f"Processing {img_path} ...")

            boxes = detect_regions(img_path, use_sliding=False)
            preds = classify_image(model, img_path, boxes, device=device)

            # Draw boxes and save output image
            draw_boxes_on_image(img_path, preds, out_path=out_path)
            print(f"Saved {out_path}")

        elif i <= len(demo_images):
            # Save demo image with "no checkpoint" note (no model)
            img_path = demo_images[i - 1]
            im = Image.open(img_path).convert("RGB")
            draw = Image.new("RGB", im.size, (0, 0, 0))  # Unused, can be removed
            im.save(out_path)
            print(f"Saved (no model) {out_path}")

        else:
            # Save placeholder image if no demo image is provided
            placeholder = Image.new("RGB", (640, 480), (50, 50, 50))
            from PIL import ImageDraw, ImageFont
            d = ImageDraw.Draw(placeholder)
            d.text((10, 10), "Placeholder - no demo image provided", fill=(255, 255, 255))
            placeholder.save(out_path)
            print(f"Saved placeholder {out_path}")

if __name__ == "__main__":
    main()
