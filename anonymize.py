"""Simple anonymizer that processes all media files in the media/ folder."""
# ruff: noqa: PLR0912, PLR0915, ANN001, ANN201, C901

import json
import logging
import shutil
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pybboxes as pbx
from natsort import natsorted
from rich.console import Console
from rich.progress import track
from ultralytics import YOLO

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
console = Console()

# Configuration
MODEL_PATH = "model/best.pt"
MEDIA_PATH = Path("media")
DETECTION_CONF_THRESH = 0.1
GPU_AVAIL = False
BLUR_RADIUS = 31

# Output directories
OUTPUT_BASE = Path("./out")
BLURRED_FOLDER = OUTPUT_BASE / "blurred"
NO_DETECTIONS_FOLDER = OUTPUT_BASE / "no_detections"

# Create output directories
BLURRED_FOLDER.mkdir(parents=True, exist_ok=True)
NO_DETECTIONS_FOLDER.mkdir(parents=True, exist_ok=True)


def blur_regions(image: np.ndarray, regions: list) -> np.ndarray:
    """Anonymize regions by inpainting with surrounding colors."""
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

            # Create a mask for inpainting
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            mask[y1_pad:y2_pad, x1_pad:x2_pad] = 255

            # Use OpenCV's inpainting to fill the region intelligently
            image = cv2.inpaint(image, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    return image


def process_all_media():
    """Process all images and videos in the media folder."""
    console.print("🚀 Starting anonymization process...", style="bold green")

    # Load YOLO model
    console.print(f"Loading YOLO model from {MODEL_PATH}...", style="bold green")
    model = YOLO(MODEL_PATH)

    # Find all media files
    image_extensions = ["*.jpg", "*.jpeg", "*.JPG", "*.JPEG", "*.png", "*.PNG", "*.bmp", "*.BMP"]
    video_extensions = ["*.mp4", "*.avi", "*.mov", "*.mkv", "*.wmv", "*.flv"]

    images = []
    for ext in image_extensions:
        images.extend(MEDIA_PATH.glob(ext))
    images = sorted(images)

    videos = []
    for ext in video_extensions:
        videos.extend(MEDIA_PATH.glob(ext))
    videos = natsorted([str(v) for v in videos])

    console.print(f"Found {len(images)} images and {len(videos)} videos", style="bold cyan")

    # Process Images
    if images:
        console.print("\n📸 Processing Images...", style="bold yellow")
        process_images(model, images)

    # Process Videos
    if videos:
        console.print("\n🎥 Processing Videos...", style="bold yellow")
        process_videos(model, videos)

    console.print("\n✅ Done! Check the output folders:", style="bold green")
    console.print(f"  - Blurred files: {BLURRED_FOLDER}", style="cyan")
    console.print(f"  - No detections: {NO_DETECTIONS_FOLDER}", style="cyan")


def process_images(model, images):
    """Process all images."""
    # Run YOLO detection
    device = "cuda:0" if GPU_AVAIL else "cpu"
    console.print(f"Running YOLO detection on images (device: {device})...", style="bold green")

    # Use stream=True to avoid loading all results into RAM at once
    results = model(
        source=str(MEDIA_PATH),
        save=False,
        save_txt=True,
        conf=DETECTION_CONF_THRESH,
        device=device,
        project="runs/detect/",
        name="yolo_images_pred",
        stream=True,
    )
    # Consume the generator to ensure all predictions are saved
    for _ in results:
        pass

    # Create temp annotation directory
    annot_txt_path = Path("annot_txt")
    if annot_txt_path.exists():
        shutil.rmtree(annot_txt_path)
    annot_txt_path.mkdir(exist_ok=True)

    # Find the latest YOLO prediction folder
    detect_path = Path("runs/detect/")
    yolo_pred_folders = sorted(detect_path.glob("yolo_images_pred*"))
    if yolo_pred_folders:
        annot_dir = yolo_pred_folders[-1] / "labels"
    else:
        annot_dir = detect_path / "yolo_images_pred" / "labels"
        logger.warning("No YOLO prediction folders found, using default path")

    # Create a mapping of image filenames to their dimensions
    image_dimensions = {}
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is not None:
            height, width = img.shape[:2]
            image_dimensions[img_path.stem] = (width, height)

    # Convert YOLO annotations to VOC format
    for file_path in annot_dir.iterdir():
        if file_path.suffix == ".txt":
            img_stem = file_path.stem
            if img_stem in image_dimensions:
                img_width, img_height = image_dimensions[img_stem]

                with file_path.open() as fin:
                    for line_text in fin:
                        bbox_coords = [float(item) for item in line_text.split()[1:]]
                        bbox_voc = cast(
                            "tuple[float, float, float, float]",
                            pbx.convert_bbox(
                                bbox_coords,
                                from_type="yolo",
                                to_type="voc",
                                image_size=(img_width, img_height),
                            ),
                        )
                        x1, y1, x2, y2 = bbox_voc
                        data_string = f"{x1} {y1} {x2} {y2}"

                        output_file = annot_txt_path / file_path.name
                        with output_file.open("a") as f:
                            f.write(data_string + "\n")

    # Process images with detections
    txt_files = [f for f in annot_txt_path.iterdir() if f.suffix == ".txt"]
    images_with_detections = set()

    for txt_file in track(txt_files, description="Blurring images"):
        # Read bounding boxes
        with txt_file.open() as f:
            lines = f.readlines()

        bboxes = []
        for line in lines:
            values = line.strip().split()
            x_min, y_min, x_max, y_max = map(int, values)
            bboxes.append([x_min, y_min, x_max, y_max])

        # Find corresponding image
        image_path = None
        for img in images:
            if img.stem == txt_file.stem:
                image_path = img
                break

        if image_path is None:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        # Apply blur
        image = blur_regions(image, bboxes)
        images_with_detections.add(image_path.stem)

        # Save blurred image
        output_file = image_path.stem + "_blurred" + image_path.suffix
        output_path = BLURRED_FOLDER / output_file
        cv2.imwrite(str(output_path), image)

    # Copy images without detections
    for img in images:
        if img.stem not in images_with_detections:
            shutil.copy(img, NO_DETECTIONS_FOLDER / img.name)

    # Cleanup
    if annot_txt_path.exists():
        shutil.rmtree(annot_txt_path)

    console.print(f"✓ Processed {len(images_with_detections)} images with detections", style="green")
    console.print(f"✓ Copied {len(images) - len(images_with_detections)} images without detections", style="green")


def process_videos(model, videos):
    """Process all videos."""
    # Run YOLO detection
    device = "cuda:0" if GPU_AVAIL else "cpu"
    console.print(f"Running YOLO detection on videos (device: {device})...", style="bold green")

    # Use stream=True to avoid loading all results into RAM at once
    results = model(
        source=str(MEDIA_PATH),
        save=False,
        save_txt=True,
        conf=DETECTION_CONF_THRESH,
        device=device,
        project="runs/detect/",
        name="yolo_videos_pred",
        stream=True,
    )
    # Consume the generator to ensure all predictions are saved
    for _ in results:
        pass

    # Generate JSONs from YOLO annotations
    console.print("Generating detection JSONs...", style="bold green")
    annot_jsons_path = Path("annot_jsons")
    annot_jsons_path.mkdir(exist_ok=True)

    for video in videos:
        video_path = Path(video)
        vid_name = video_path.stem

        vid = cv2.VideoCapture(video)
        height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid.release()

        data_dict: dict[int, list] = {}
        labels_path = Path("runs/detect/yolo_videos_pred/labels/")
        annot_files = natsorted(list(labels_path.glob(f"{vid_name}_*.txt")))

        try:
            for file_path in annot_files:
                if file_path.suffix == ".txt":
                    frame_num = int(file_path.stem.split("_")[-1])
                    with file_path.open() as fin:
                        for line_text in fin:
                            bbox_coords = [float(item) for item in line_text.split()[1:]]
                            bbox_voc = cast(
                                "tuple[float, float, float, float]",
                                pbx.convert_bbox(
                                    bbox_coords,
                                    from_type="yolo",
                                    to_type="voc",
                                    image_size=(width, height),
                                ),
                            )
                            if frame_num not in data_dict:
                                data_dict[frame_num] = []
                            x1, y1, x2, y2 = bbox_voc
                            data_dict[frame_num].append([x1, y1, x2, y2])

            json_file = annot_jsons_path / f"{vid_name}.json"
            with json_file.open("w") as f:
                json.dump(data_dict, f)
        except (OSError, ValueError) as e:
            logger.info("Could not process annotations for %s. Error: %s", video, e)

    # Process videos
    videos_with_detections = 0
    for video in track(videos, description="Blurring videos"):
        video_path = Path(video)
        vid_name = video_path.stem

        json_path = annot_jsons_path / f"{vid_name}.json"
        if json_path.exists():
            with json_path.open() as f_json:
                data = json.load(f_json)

                video_capture = cv2.VideoCapture(video)
                out_vid_path = BLURRED_FOLDER / f"{vid_name}.mp4"

                frame_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                frame_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                frame_size = (frame_width, frame_height)

                fps = round(video_capture.get(cv2.CAP_PROP_FPS))
                fourcc = cv2.VideoWriter.fourcc(*"avc1")
                output_video = cv2.VideoWriter(str(out_vid_path), fourcc, fps, frame_size)

                count = 1
                while True:
                    ret, frame = video_capture.read()
                    if not ret:
                        break

                    if str(count) in data:
                        frame = blur_regions(frame, data[str(count)])

                    output_video.write(frame)
                    count += 1

                video_capture.release()
                output_video.release()
            videos_with_detections += 1
        else:
            shutil.copy(video, NO_DETECTIONS_FOLDER)

    # Cleanup
    runs_path = Path("runs")
    if runs_path.exists():
        shutil.rmtree(runs_path)

    if annot_jsons_path.exists():
        shutil.rmtree(annot_jsons_path)

    console.print(f"✓ Processed {videos_with_detections} videos with detections", style="green")
    console.print(f"✓ Copied {len(videos) - videos_with_detections} videos without detections", style="green")


if __name__ == "__main__":
    process_all_media()
