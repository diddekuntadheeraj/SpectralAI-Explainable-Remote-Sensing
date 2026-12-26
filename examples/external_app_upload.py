"""
Example external application client calling SpectralAI live analysis API.
Usage:
    python examples/external_app_upload.py path/to/image.tif
"""
import json
import os
import sys
import urllib.request
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        print("Usage: python examples/external_app_upload.py <path-to-tif-or-png>")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    api_key = os.getenv("SPECTRALAI_API_KEY", "spectralai-dev-key-2026")
    boundary = "----SpectralAIBoundary7MA4YWxkTrZu0gW"
    file_bytes = img_path.read_bytes()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{img_path.name}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + file_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        "http://127.0.0.1:8000/api/v1/analyze",
        data=body,
        headers={
            "X-API-Key": api_key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode())

    print("Analysis ID:", data["analysis_id"])
    print("Predicted Class:", data["predicted_class"], f"({data['confidence']*100:.2f}%)")
    print("Available Bands:", len(data["available_bands"]), data["input_mode"])
    print("Bounding Boxes:", json.dumps(data["detections"]["boxes"], indent=2))
    print("Segmentation Coverage:", data["segmentation"]["class_area_pct"])


if __name__ == "__main__":
    main()
