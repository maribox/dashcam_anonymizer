"""Module for blurring detected objects in images using YOLO model."""

import argparse
import logging
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pybboxes as pbx
import yaml
from ultralytics import YOLO  # pyright: ignore[reportPrivateImportUsage]

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--config", help="path of the training configuration file", required=True)
args = parser.parse_args()

annot_txt_path = Path("annot_txt")
if annot_txt_path.exists():
    shutil.rmtree(annot_txt_path)

# Reading the configuration file
config_path = Path(args.config)
with config_path.open() as f:
    try:
        config: dict[str, Any] = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        error_msg = f"Error parsing YAML config: {exc}"
        raise ValueError(error_msg) from exc

model = YOLO(config["model_path"])

if config["gpu_avail"]:
    _ = model(
        source=config["images_path"],
        save=False,
        save_txt=True,
        conf=config["detection_conf_thresh"],
        device="cuda:0",
        project="runs/detect/",
        name="yolo_images_pred",
    )
else:
    _ = model(
        source=config["images_path"],
        save=False,
        save_txt=True,
        conf=config["detection_conf_thresh"],
        device="cpu",
        project="runs/detect/",
        name="yolo_images_pred",
    )


images_path = Path(config["images_path"])
# Find all image files (common formats)
image_extensions = ["*.jpg", "*.jpeg", "*.JPG", "*.JPEG", "*.png", "*.PNG", "*.bmp", "*.BMP"]
images = []
for ext in image_extensions:
    images.extend(images_path.glob(ext))
images = sorted(images)

annot_txt_path.mkdir(exist_ok=True)

# Find the latest YOLO prediction folder
detect_path = Path("runs/detect/")
yolo_pred_folders = sorted(detect_path.glob("yolo_images_pred*"))
if yolo_pred_folders:
    annot_dir = yolo_pred_folders[-1] / "labels"
else:
    annot_dir = detect_path / "yolo_images_pred" / "labels"
    logger.warning("No YOLO prediction folders found, using default path")

logger.info("Using annotations from: %s", annot_dir)

# Create a mapping of image filenames to their dimensions
image_dimensions = {}
for img_path in images:
    img = cv2.imread(str(img_path))
    if img is not None:
        height, width = img.shape[:2]
        image_dimensions[img_path.stem] = (width, height)

last_file = "unknown"
try:
    for file_path in annot_dir.iterdir():
        if file_path.suffix == ".txt":
            last_file = file_path.name
            # Get dimensions for this specific image
            img_stem = file_path.stem
            if img_stem in image_dimensions:
                img_width, img_height = image_dimensions[img_stem]

                with file_path.open() as fin:
                    for line_text in fin:
                        bbox_coords = [float(item) for item in line_text.split()[1:]]
                        bbox_voc = pbx.convert_bbox(
                            bbox_coords,
                            from_type="yolo",
                            to_type="voc",
                            image_size=(img_width, img_height),
                        )
                        # bbox_voc is a tuple (x1, y1, x2, y2)
                        data_string = f"{bbox_voc[0]} {bbox_voc[1]} {bbox_voc[2]} {bbox_voc[3]}"  # type: ignore[index]

                        output_file = annot_txt_path / file_path.name
                        with output_file.open("a") as f:
                            f.write(data_string + "\n")
            else:
                logger.warning("Image dimensions not found for %s", img_stem)
except (OSError, ValueError, IndexError) as e:
    logger.info("File %s has no detected objects or error: %s", last_file, e)


def blur_regions(image: np.ndarray, regions: list) -> np.ndarray:
    """Anonymizes regions by inpainting with surrounding colors."""
    for region in regions:
        x1, y1, x2, y2 = region
        x1, y1, x2, y2 = round(x1), round(y1), round(x2), round(y2)

        # Ensure coordinates are within image bounds
        y1, y2 = max(0, y1), min(image.shape[0], y2)
        x1, x2 = max(0, x1), min(image.shape[1], x2)

        if x1 < x2 and y1 < y2:
            # Expand the region slightly to ensure complete coverage
            padding = 3
            y1_pad = max(0, y1 - padding)
            y2_pad = min(image.shape[0], y2 + padding)
            x1_pad = max(0, x1 - padding)
            x2_pad = min(image.shape[1], x2 + padding)

            # Create a mask for inpainting (white = area to inpaint, black = keep)
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            mask[y1_pad:y2_pad, x1_pad:x2_pad] = 255

            # Use OpenCV's inpainting to fill the region intelligently
            # This will blend with surrounding pixels and follow edges/textures
            # INPAINT_TELEA is fast and good for smooth fills
            image = cv2.inpaint(image, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    return image


txt_folder = Path("annot_txt")
image_folder = Path(config["images_path"])
output_folder = Path(config["output_folder"])

# Create the output folder if it doesn't exist
output_folder.mkdir(parents=True, exist_ok=True)

# List all text files in the 'annot_txt' folder
txt_files = [f for f in txt_folder.iterdir() if f.suffix == ".txt"]

for txt_file in txt_files:
    # Read the text file containing bounding box information
    with txt_file.open() as f:
        lines = f.readlines()

    # Extract bounding box coordinates from the txt file
    bboxes = []
    for line in lines:
        values = line.strip().split()
        x_min, y_min, x_max, y_max = map(int, values)  # Assuming VOC format
        bboxes.append([x_min, y_min, x_max, y_max])

    # Find the corresponding image (search for matching stem with any extension)
    image_path = None
    for img in images:
        if img.stem == txt_file.stem:
            image_path = img
            break

    if image_path is None:
        logger.warning("Image file not found for %s", txt_file.stem)
        continue

    image = cv2.imread(str(image_path))
    if image is None:
        logger.warning("Could not read image %s", image_path)
        continue

    # Apply Gaussian blur to each bounding box region
    for _bbox in bboxes:
        image = blur_regions(image, bboxes)

    # Save the blurred image to the output folder (always as .jpg)
    output_file = txt_file.stem + "_blurred.jpg"
    output_path = output_folder / output_file
    cv2.imwrite(str(output_path), image)

logger.info("The blurred images are saved in Directory: %s", config["output_folder"])
