import io
import threading
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from src.common import CLASSES
from src.data import frame, to_tensor
from src.models import build_model, cam_layer
from src.train import FORMAT, load_checkpoint

MAX_BYTES = 10 * 1024**2
MAX_PIXELS = 24_000_000
VALID_FORMATS = {"JPEG", "PNG"}


def decode_image(payload):
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("Tệp phải có dung lượng từ 1 byte đến 10 MB.")
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format not in VALID_FORMATS:
                raise ValueError("Chỉ hỗ trợ ảnh JPEG hoặc PNG.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Ảnh vượt giới hạn 24 megapixel.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Vui lòng chọn ảnh tĩnh JPEG hoặc PNG.")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Không đọc được ảnh MRI. Hãy chọn tệp JPEG hoặc PNG hợp lệ.") from error


def restore_model(path):
    checkpoint = load_checkpoint(path)
    if checkpoint["format"] != FORMAT or checkpoint["classes"] != list(CLASSES):
        raise ValueError("Checkpoint không tương thích với phiên bản hiện tại.")
    config = checkpoint["config"]
    model = build_model(config["model"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config, checkpoint["epoch"]


def gradcam_map(score, feature_map, output_size):
    gradient = torch.autograd.grad(score, feature_map)[0]
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = (weights * feature_map).sum(dim=1, keepdim=True).relu()
    cam = torch.nn.functional.interpolate(cam, size=output_size, mode="bilinear", align_corners=False)[0, 0]
    return (cam / cam.amax().clamp_min(torch.finfo(cam.dtype).eps)).detach().cpu().numpy()


def heat_overlay(canvas, heat):
    color = matplotlib.colormaps["turbo"](heat)[..., :3]
    alpha = heat[..., None] * 0.55
    overlay = np.asarray(canvas) * (1 - alpha) + color * 255 * alpha
    return overlay.astype(np.uint8)


def gradcam(model, name, image_tensor):
    activation = []

    def save_output(module, inputs, output):
        activation.append(output)

    handle = cam_layer(model, name).register_forward_hook(save_output)
    try:
        with torch.enable_grad():
            logits = model(image_tensor.detach().requires_grad_(True))
            predicted = int(logits.argmax(dim=1).item())
            cam = gradcam_map(logits[0, predicted], activation[0], image_tensor.shape[-2:])
            return logits[0].detach().softmax(dim=0).cpu().numpy(), cam
    finally:
        handle.remove()


class Predictor:
    def __init__(self, checkpoint):
        self.model, self.config, self.epoch = restore_model(Path(checkpoint))
        self.lock = threading.Lock()

    def predict(self, image):
        canvas = frame(image, self.config["size"])
        with self.lock:
            probabilities, heat = gradcam(
                self.model, self.config["model"], to_tensor(canvas).unsqueeze(0),
            )
        return {
            "probabilities": probabilities, "prediction": int(probabilities.argmax()),
            "frame": canvas, "heatmap": heat, "overlay": Image.fromarray(heat_overlay(canvas, heat)),
        }
