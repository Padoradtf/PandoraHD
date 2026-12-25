
import io
import os
import sys
import base64

import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

# Compatibilidad entre BasicSR 1.4.2 y TorchVision 0.17.2
import torchvision.transforms.functional as tv_functional

sys.modules.setdefault(
    "torchvision.transforms.functional_tensor",
    tv_functional
)

# Importar BasicSR y Real-ESRGAN después de la corrección
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


app = Flask(__name__)
CORS(app)

models_cache = {}


def get_upsampler(model_type="anime", scale=4):
    key = f"{model_type}_{scale}"

    if key in models_cache:
        return models_cache[key]

    if model_type == "anime":
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=6,
            num_grow_ch=32,
            scale=4
        )

        model_path = (
            "https://github.com/xinntao/Real-ESRGAN/releases/"
            "download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
        )

    else:
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=4
        )

        model_path = (
            "https://github.com/xinntao/Real-ESRGAN/releases/"
            "download/v0.1.0/RealESRGAN_x4plus.pth"
        )

    upsampler = RealESRGANer(
        scale=4,
        model_path=model_path,
        model=model,
        tile=256,
        tile_pad=10,
        pre_pad=0,
        half=False
    )

    models_cache[key] = upsampler

    return upsampler


def refine_alpha_edges(alpha_channel, edge_strength=0.35):
    if edge_strength <= 0:
        return alpha_channel

    a_norm = alpha_channel.astype(np.float32) / 255.0

    boost = 1.0 + edge_strength

    a_refined = np.clip(
        (a_norm - 0.5) * boost + 0.5,
        0.0,
        1.0
    )

    return (a_refined * 255.0).astype(np.uint8)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "ok",
        "message": "API de escalado Real-ESRGAN activa"
    })


@app.route("/upscale", methods=["POST"])
def upscale():
    try:
        if "image" in request.files:
            file = request.files["image"]
            img_bytes = file.read()

        elif request.is_json and "image" in request.json:
            img_b64 = request.json["image"]

            if "," in img_b64:
                img_b64 = img_b64.split(",")[1]

            img_bytes = base64.b64decode(img_b64)

        else:
            return jsonify({
                "error": "No se proporcionó ninguna imagen"
            }), 400

        if request.form:
            model_type = request.form.get("model", "anime")
            scale = int(request.form.get("scale", 4))

        elif request.is_json:
            model_type = request.json.get("model", "anime")
            scale = int(request.json.get("scale", 4))

        else:
            model_type = "anime"
            scale = 4

        pil_img = Image.open(
            io.BytesIO(img_bytes)
        ).convert("RGBA")

        img_np = np.array(pil_img)

        rgb = img_np[:, :, :3]
        alpha = img_np[:, :, 3]

        bgr = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2BGR
        )

        upsampler = get_upsampler(
            model_type=model_type,
            scale=scale
        )

        output_bgr, _ = upsampler.enhance(
            bgr,
            outscale=scale
        )

        output_rgb = cv2.cvtColor(
            output_bgr,
            cv2.COLOR_BGR2RGB
        )

        h, w = output_rgb.shape[:2]

        alpha_resized = cv2.resize(
            alpha,
            (w, h),
            interpolation=cv2.INTER_CUBIC
        )

        alpha_refined = refine_alpha_edges(
            alpha_resized
        )

        output_rgba = np.dstack((
            output_rgb,
            alpha_refined
        ))

        result_img = Image.fromarray(
            output_rgba,
            mode="RGBA"
        )

        buffered = io.BytesIO()

        result_img.save(
            buffered,
            format="PNG"
        )

        result_b64 = base64.b64encode(
            buffered.getvalue()
        ).decode("utf-8")

        return jsonify({
            "status": "success",
            "image": f"data:image/png;base64,{result_b64}"
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port
    )
