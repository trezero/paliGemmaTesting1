import os
import cv2
import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq
from dotenv import load_dotenv
import sys

# Add Detic and CenterNet2 to path BEFORE any detectron2 imports
sys.path.insert(0, "F:/GithubToolRepos/paliGemmaTesting1/Detic")
sys.path.insert(0, "F:/GithubToolRepos/paliGemmaTesting1/Detic/third_party/CenterNet2")

# Force register Detic and CenterNet2 modules
import centernet  # noqa
from centernet.config import add_centernet_config
import detic  # noqa
from detic.config import add_detic_config


# Load environment variables from .env
load_dotenv()
HF_TOKEN = os.environ.get("HF_TOKEN")

from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detic.modeling.utils import reset_cls_test
from segment_anything import sam_model_registry, SamPredictor


if len(sys.argv) < 3:
    print("Usage: python run_pipeline.py <video_path> <prompt>")
    exit(1)

INPUT_VIDEO = sys.argv[1]
PROMPT = sys.argv[2]


# ---------- CONFIGURATION ----------
PALIGEMMA_MODEL = "google/paligemma-3b-mix-448"
DETIC_CONFIG = "Detic/configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml"
DETIC_WEIGHTS = "models/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth"
SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"
OUTPUT_DIR = "output_frames"
FRAME_INTERVAL = 30  # every Nth frame (assuming 30 fps = 1 sec)
OUTPUT_VIDEO = "annotated_output.mp4"

# ---------- SETUP ----------
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load PaliGemma
processor = AutoProcessor.from_pretrained(PALIGEMMA_MODEL, token=HF_TOKEN)
model = AutoModelForVision2Seq.from_pretrained(PALIGEMMA_MODEL, torch_dtype=torch.float16, token=HF_TOKEN).to("cuda")

# Require the user to provide an image file (e.g., test_frame.jpg) for PaliGemma
IMAGE_PATH = os.environ.get("PROMPT_IMAGE", "media/samplePepper.png")
if not os.path.isfile(IMAGE_PATH):
    raise FileNotFoundError(f"Prompt image not found: {IMAGE_PATH}")

input_img = Image.open(IMAGE_PATH).convert("RGB")
inputs = processor(images=input_img, text=PROMPT, return_tensors="pt").to("cuda")
generate_ids = model.generate(**inputs, max_new_tokens=64)
description = processor.batch_decode(generate_ids, skip_special_tokens=True)[0]
object_label = description.replace("The image shows", "").split()[0].lower()
print(f"[PaliGemma → Detic prompt]: {object_label}")

# Verify metadata exists
metadata_path = os.path.join(os.path.dirname(__file__), "datasets", "metadata", "lvis-21k_clip_a+cname.npy")
# Debug output
print(f"Looking for metadata at: {metadata_path}")
print(f"File exists: {os.path.exists(metadata_path)}")
print(f"Current working directory: {os.getcwd()}")
if not os.path.exists(metadata_path):
    raise FileNotFoundError(
        f"Detic metadata file not found: {metadata_path}\n"
        "Download it from: https://dl.fbaipublicfiles.com/detic/lvis-21k_clip_a+cname.npy\n"
        "and place it in datasets/metadata/"
    )

# Setup Detic
cfg = get_cfg()
add_centernet_config(cfg)
add_detic_config(cfg)
cfg.merge_from_file(DETIC_CONFIG)
cfg.MODEL.WEIGHTS = DETIC_WEIGHTS
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
cfg.MODEL.DEVICE = "cuda"
predictor = DefaultPredictor(cfg)
reset_cls_test(predictor.model, [object_label], "CLIP")

# Setup SAM
sam = sam_model_registry["vit_h"](checkpoint=SAM_CHECKPOINT).to("cuda")
sam_predictor = SamPredictor(sam)

# ---------- VIDEO PROCESSING ----------
cap = cv2.VideoCapture(INPUT_VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (frame_w, frame_h))

frame_idx = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % FRAME_INTERVAL == 0:
        # Convert to RGB for Detic and SAM
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        # Detic detection
        detic_outputs = predictor(frame)
        instances = detic_outputs["instances"].to("cpu")

        # Set image for SAM
        sam_predictor.set_image(rgb_frame)

        # Draw bounding boxes and SAM masks
        for i, box in enumerate(instances.pred_boxes):
            box_np = box.tensor.numpy()[0].astype(int)
            x1, y1, x2, y2 = box_np

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # SAM segmentation (optional overlay)
            masks, _, _ = sam_predictor.predict(box=box_np[np.newaxis, :], multimask_output=False)
            mask = masks[0].astype(np.uint8) * 255
            mask = cv2.merge([mask, mask, mask])
            frame = cv2.addWeighted(frame, 1, mask, 0.4, 0)

        # Save intermediate frame (optional)
        cv2.imwrite(f"{OUTPUT_DIR}/frame_{frame_idx:06d}.jpg", frame)

    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
print(f"Done. Output saved to {OUTPUT_VIDEO}")
