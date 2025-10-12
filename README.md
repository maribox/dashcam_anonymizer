# Dashcam Anonymizer 🕵🏻‍♂️

Blur faces and license plates in images and videos using YOLOv8.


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

