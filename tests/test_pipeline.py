import asyncio
import io
import unittest

import cv2
import numpy as np
import torch
from fastapi import HTTPException, UploadFile

from src import auth, config, models, reports
from src.vision_analysis import analyze_tensor_bundle, decode_uploaded_image
from src.xai import compute_gradcam, compute_integrated_gradients, compute_lime_multispectral


class TestGeoConceptPipeline(unittest.TestCase):
    def test_cnn_and_vit_forward_and_xai(self):
        x = torch.rand(2, config.IN_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE)
        for arch in ["cnn", "vit"]:
            m = models.build_model(arch)
            m.eval()
            det = m.forward_details(x)
            self.assertEqual(tuple(det["logits"].shape), (2, config.NUM_CLASSES))
            self.assertEqual(tuple(det["features"].shape), (2, 128))
            self.assertEqual(tuple(det["band_weights"].shape), (2, config.IN_CHANNELS))

            gcam, pred, probs = compute_gradcam(m, x[0])
            self.assertEqual(gcam.shape, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            self.assertEqual(len(probs), config.NUM_CLASSES)

            ig = compute_integrated_gradients(m, x[0], target_class=pred, n_steps=4)
            self.assertEqual(ig["spatial_map"].shape, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            self.assertEqual(len(ig["band_share"]), config.IN_CHANNELS)

        lime_res = compute_lime_multispectral(models.build_model("cnn"), x[0], num_samples=24, n_segments=10)
        self.assertEqual(lime_res["spatial_map"].shape, (config.IMAGE_SIZE, config.IMAGE_SIZE))

    def test_auth_and_api_key(self):
        tok = auth.create_token(config.ADMIN_USER)
        self.assertEqual(auth.verify_token(tok), config.ADMIN_USER)
        self.assertEqual(auth.require_client_auth(x_api_key=config.SPECTRALAI_API_KEY), "api-key-client")
        with self.assertRaises(HTTPException) as ctx:
            auth.require_client_auth(authorization=None, x_api_key="wrong-key")
        self.assertEqual(ctx.exception.status_code, 401)

    def test_rgb_upload_opencv_segmentation_and_boxes(self):
        from backend.app import health, upload_and_analyze

        res = health()
        self.assertEqual(res["status"], "ok")

        # Create a synthetic 128x128 RGB PNG in memory and run live OpenCV + PyTorch analysis
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        img[:, :, 1] = 140  # green foliage tone
        img[20:90, 20:90, 0] = 200
        ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        self.assertTrue(ok)

        decoded = decode_uploaded_image("sample_crop.png", buf.tobytes())
        self.assertEqual(decoded["band_count"], 3)

        upload = UploadFile(filename="sample_crop.png", file=io.BytesIO(buf.tobytes()))
        out = asyncio.run(upload_and_analyze(upload, arch="cnn", client="unittest"))
        self.assertIn("predicted_class", out)
        self.assertIn("segmentation", out)
        self.assertIn("detections", out)
        self.assertIn("xai", out)
        self.assertEqual(out["band_count"], 3)

    def test_downloadable_reports(self):
        html_bytes, mime, fname = reports.build_project_report("html")
        self.assertEqual(mime, "text/html")
        self.assertIn(b"SpectralAI", html_bytes)
        csv_bytes, mime_csv, _ = reports.build_project_report("csv")
        self.assertEqual(mime_csv, "text/csv")
        self.assertGreater(len(csv_bytes), 10)


if __name__ == "__main__":
    unittest.main()
