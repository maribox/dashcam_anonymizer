# Dashcam Anonymizer 🕵🏻‍♂️

Blur faces and license plates in images and videos using YOLOv8.

## Before / After

<p align="center">
<img src="media/face_blur.jpg" width="400"/>
<img src="out/blurred/face_blur_blurred.jpg" width="400"/>
</p>

## Setup

```bash
git clone https://github.com/maribox/dashcam_anonymizer.git
cd dashcam_anonymizer
```

## Usage

1. Put your images/videos in the `media/` folder
2. Run:
```bash
uv run anonymize.py
```

That's it! Blurred files go to `out/blurred/`, unprocessed files to `out/no_detections/`.

## Requirements

- Python 3.10+
- uv package manager

## Credits

Based on the original project by [Varun Gupta](https://github.com/varungupta31/dashcam_anonymizer)

