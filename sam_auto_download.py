import os
import requests

SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
SAM_PATH = "sam_vit_h_4b8939.pth"

if os.path.exists(SAM_PATH):
    print(f"SAM checkpoint already exists: {SAM_PATH}")
else:
    print(f"Downloading SAM checkpoint from {SAM_URL}...")
    with requests.get(SAM_URL, stream=True) as r:
        r.raise_for_status()
        with open(SAM_PATH, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
    print(f"Downloaded SAM checkpoint to {SAM_PATH}")
