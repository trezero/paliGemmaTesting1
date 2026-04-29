FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Install system packages
RUN apt-get update && apt-get install -y \
    git curl wget ffmpeg build-essential cmake \
    libglib2.0-0 libsm6 libxext6 libxrender-dev \
    python3 python3-pip python-is-python3 libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --upgrade pip

# Install Python packages
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
RUN pip install transformers timm opencv-python Pillow ftfy \
    accelerate bitsandbytes \
    pycocotools scipy

# Clone and install Detectron2
RUN pip install 'git+https://github.com/facebookresearch/detectron2.git'

# Clone SAM (Segment Anything)
RUN git clone https://github.com/facebookresearch/segment-anything.git /app/segment-anything
RUN pip install -e /app/segment-anything

# Clone Detic
RUN git clone https://github.com/facebookresearch/Detic.git /app/Detic
WORKDIR /app/Detic
RUN pip install -r requirements.txt
ENV DETIC_ROOT=/app/Detic

# Copy main app logic
WORKDIR /app
COPY . .

# Entrypoint
CMD ["python3", "run_pipeline.py"]
