# Dashcam Anonymizer 🕵🏻‍♂️

Blur faces and license plates in images and videos using YOLOv8.

## Setup

```bash
git clone https://github.com/maribox/dashcam_anonymizer.git
cd dashcam_anonymizer

# Download the pre-trained YOLO model from the original author's Google Drive
# Note: This link is from the original repository by Varun Gupta
# (https://github.com/varungupta31/dashcam_anonymizer)
# Download and use at your own risk - not maintained by this fork
mkdir -p model
uv run gdown 1uV8IMuGDbmDabdjyeSy4SUKV9OS-ULbe -O model/best.pt
```

## Usage

1. Put your images/videos in the `media/` folder
2. Run:
```bash
uv run anonymize.py
```

Blurred files go to `out/blurred/`, unprocessed files to `out/no_detections/`.

## Credits

Based on the original project by [Varun Gupta](https://github.com/varungupta31/dashcam_anonymizer)
