import os
import zipfile
import requests
from tqdm import tqdm

ESC50_ZIP_URL = "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip"
ZIP_PATH = "esc50.zip"

def download_and_extract_esc50():
    if os.path.exists("ESC-50-master/audio"):
        print("ESC-50 dataset already exists and is ready!")
        return

    print("Connecting to GitHub to fetch ESC-50 dataset (~600 MB)...")
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(ESC50_ZIP_URL, headers=headers, stream=True)
    
    if response.status_code != 200:
        raise RuntimeError(f"Download failed. Server returned status: {response.status_code}")

    total_size_in_bytes = int(response.headers.get('content-length', 0))
    block_size = 1024 * 1024  # 1 MB chunks

    # Initialize live visual progress bar
    progress_bar = tqdm(
        total=total_size_in_bytes,
        unit='iB',
        unit_scale=True,
        desc="Downloading ESC-50",
        dynamic_ncols=True
    )

    with open(ZIP_PATH, 'wb') as file:
        for chunk in response.iter_content(chunk_size=block_size):
            if chunk:
                file.write(chunk)
                progress_bar.update(len(chunk))
    progress_bar.close()

    if total_size_in_bytes != 0 and progress_bar.n != total_size_in_bytes:
        print("Warning: Content length mismatch. File may be incomplete.")

    print("\nDownload complete! Unzipping audio files (this takes ~15 seconds)...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        zip_ref.extractall(".")

    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)

    print("ESC-50 dataset successfully downloaded and extracted to 'ESC-50-master/audio'!")

if __name__ == "__main__":
    download_and_extract_esc50()