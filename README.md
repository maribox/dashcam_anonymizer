# Dashcam Anonymizer 🕵🏻‍♂️

Blur faces and license plates in images and videos using YOLOv8.


## Setup

```bash
git clone https://github.com/maribox/dashcam_anonymizer.git
cd dashcam_anonymizer
```

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager

If you don't have `uv` installed:
```bash
# On Linux/macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or use pip
pip install uv
```

## Usage

1. Put your images/videos in the `media/` folder
2. Run:
```bash
uv run anonymize.py
```

That's it! Blurred files go to `out/blurred/`, unprocessed files to `out/no_detections/`.

## How it works

The script will:
- Automatically detect faces and license plates using a pre-trained YOLO model
- Apply intelligent inpainting to blur detected regions
- Process all images (JPG, PNG, BMP) and videos (MP4, AVI, MOV, etc.) in the `media/` folder
- Save anonymized files to `out/blurred/`
- Save files with no detections to `out/no_detections/`

## Troubleshooting

If you encounter issues with the model:
- Ensure the `model/best.pt` file exists
- The first run may install additional dependencies (like `dill`)
- If you see module import errors, try: `uv sync --refresh`

## Credits

Based on the original project by [Varun Gupta](https://github.com/varungupta31/dashcam_anonymizer)
