# Prompt-Based Object Detection Pipeline

This project implements a scalable, containerized object detection system for videos using prompt-based detection with PaliGemma, Detic (SwinB backbone), and Segment Anything (SAM).

## Features
- Accepts videos and a natural language prompt (e.g., "Find all forklifts")
- Uses PaliGemma LLM to extract the target class from the prompt
- Uses Detic (SwinB+CLIP) for zero-shot object detection
- Optionally applies SAM for segmentation masks
- Outputs annotated videos with bounding boxes and masks
- GPU-accelerated and containerizable

---

## Setup Instructions

### 1. Clone the repository
```sh
git clone https://github.com/trezero/paliGemmaTesting1.git
cd paliGemmaTesting1
```

### 2. Create and activate a conda environment (Python 3.10 recommended)
```sh
conda create -n paliGemmaTesting310 python=3.10 -y
conda activate paliGemmaTesting310
```

### 3. Install PyTorch with CUDA support
```sh
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 4. Install the remaining dependencies
```sh
pip install -r requirements.txt
```

**If you encounter errors related to numpy/cv2 compatibility, downgrade numpy:**
```sh
pip install "numpy<2"
pip install --force-reinstall --upgrade opencv-python
```

### 5. Download model weights and config (automatic)
```sh
python weights-check.py
```
This will download:
- Detic SwinB weights (`models/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth`)
- Detic SwinB config (`configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml`)
- SAM checkpoint (`sam_vit_h_4b8939.pth`)

### 6. Prepare your input
- Place your input video in the `media/` directory (e.g., `media/input.mp4`)
- Place a seed frame image as `media/test_frame.jpg` (used for prompt extraction)

### 7. Run the pipeline
```sh
python run_pipeline.py media/input.mp4 "Find all forklifts"
```
Output will be saved as `annotated_output.mp4` in your project directory.

---

## Troubleshooting
- **cv2/numpy errors:** Downgrade numpy to <2.0 as shown above.
- **Missing weights:** Ensure `python weights-check.py` runs without errors and all files are present.
- **GPU errors:** Verify your CUDA drivers and PyTorch install match your hardware.

---

## Credits
- [PaliGemma](https://huggingface.co/google/paligemma-3b)
- [Detic (SwinB)](https://github.com/facebookresearch/Detic)
- [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything)