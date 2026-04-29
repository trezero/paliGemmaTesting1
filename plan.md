
# 📘 plan.md — Prompt-Based Object Detection Pipeline

## 📌 Project Purpose

This project implements a scalable, containerized object detection system that:

- Accepts **videos** as input
- Uses **LLM prompt-based detection** via **PaliGemma**
- Locates and visualizes objects using **Detic** (CLIP-based zero-shot detection)
- Optionally applies **Segment Anything Model (SAM)** to add segmentation masks
- Supports **on-premises GPU inference**
- Outputs **annotated videos** with bounding boxes and masks
- Can scale via Docker/Kubernetes or API integration

---

## 🧠 High-Level Architecture

```
                      ┌────────────────────────────┐
                      │        User Prompt         │
                      │   "Find all forklifts"     │
                      └────────────┬───────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │        PaliGemma LLM        │
                    │ Extracts class: "forklifts" │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │         Detic + CLIP        │
                    │  Predicts bounding boxes    │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │        SAM (optional)       │
                    │  Refines detection to masks │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │        Frame Renderer       │
                    │  Draws overlays and saves   │
                    └─────────────────────────────┘
```

---

## 📁 Current Components Implemented

| Component | Description | File |
|----------|-------------|------|
| `Dockerfile` | CUDA-enabled base with PyTorch, PaliGemma, Detic, SAM | `Dockerfile` |
| `requirements.txt` | Compatible package list for offline installs or lockfile gen | `requirements.txt` |
| `run_pipeline.py` | Full video pipeline (frame extraction → detection → overlay → video output) | `run_pipeline.py` |
| `docker-compose.yml` | Allows `docker-compose run` with CLI-based prompt + input video | `docker-compose.yml` |
| `media/` | Volume-mounted folder for input video and seed frame | `media/input.mp4`, `media/test_frame.jpg` |
| `output/` | Output folder for `annotated_output.mp4` | - |

---

## ⚙️ Runtime Flow (via Docker Compose)

```bash
docker-compose run paligemma-object-detector media/input.mp4 "Find all forklifts"
```

- Loads test frame to prime PaliGemma
- Generates a semantic class name → passed to Detic as detection class
- Iterates over video frames, detects bounding boxes
- Optionally applies SAM mask refinement
- Writes an `annotated_output.mp4` with overlays

---

## 📌 Design Principles

- Modular and loosely coupled components
- Fully GPU-accelerated with support for CUDA 12.2+
- CLI-based orchestration, easily extendable to API or DAGs (e.g., Airflow)
- Prompt-based flow enables flexibility across domains (e.g., “Find all humans in yellow vests”)

---

## 🔜 Next Steps / TODOs

| Priority | Task | Description |
|---------|------|-------------|
| 🔜 | `sam_auto_download.py` | Script to download `sam_vit_h_4b8939.pth` if missing |
| 🔜 | `weights-check.py` | Bootstrap script to validate Detic + SAM weights |
| 🧪 | `test_batch.sh` | Shell script to bulk-process multiple videos/prompts |
| 🚀 | `api_server.py` | Optional Flask or FastAPI wrapper for HTTP-based video inference |
| 🔁 | Parallel frame processing | Use `concurrent.futures` or `multiprocessing.Pool` to speed up frame loop |
| ☁️ | Kubernetes manifest | Optional Helm chart or YAML to deploy container at scale |
| 🧪 | Unit tests for bounding box merging, overlay rendering |
| 🧠 | Add Vision Encoder caching layer to avoid duplicate SAM processing |

---

## 🔗 Model Sources / Dependencies

- PaliGemma: https://huggingface.co/google/paligemma-3b
- SAM Checkpoint: https://github.com/facebookresearch/segment-anything
- Detic Model: https://github.com/facebookresearch/Detic
- CLIP Integration: https://github.com/openai/CLIP (via Detic's Zero-Shot head)
