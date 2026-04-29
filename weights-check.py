import os
import requests

REQUIRED_FILES = [
    ("models/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth", "https://dl.fbaipublicfiles.com/detic/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth"),
    ("configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml", "https://raw.githubusercontent.com/facebookresearch/Detic/main/configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml"),
    ("sam_vit_h_4b8939.pth", "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"),
]

def download_file(url, dest):
    print(f"Downloading {dest} from {url}...")
    # Ensure parent directory exists
    os.makedirs(os.path.dirname(dest), exist_ok=True) if os.path.dirname(dest) else None
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        with requests.get(url, stream=True, headers=headers) as r:
            r.raise_for_status()
            with open(dest, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        print(f"Downloaded {dest}.")
    except Exception as e:
        # Clean up partial file
        if os.path.exists(dest):
            os.remove(dest)
        print(f"Failed to download {dest}: {e}")
        raise

all_present = True
for fname, url in REQUIRED_FILES:
    if os.path.exists(fname):
        print(f"Found: {fname}")
    else:
        print(f"Missing: {fname}")
        try:
            download_file(url, fname)
        except Exception as e:
            print(f"Failed to download {fname}: {e}")
            all_present = False

if all_present:
    print("All required weights are present.")
else:
    print("Some weights could not be downloaded. Please check errors above.")
