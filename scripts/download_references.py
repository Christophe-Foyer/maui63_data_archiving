import os
import requests
from pathlib import Path

# --- PASTE YOUR URLS HERE ---
POSITIVE_URLS = [
    "https://pixabay.com/get/g922d7057c78e7a5c254606bb25cc20f988812aa52f63bcfd075c71f516f6e7188c9cda1b32fa6eedafa94a3cd716f745afee0bb47751a56d3c6c3feec9fd8cd7f9eb8e7e99bb27d20993431cbcab0108_1920.jpg?attachment=",
    "https://pixabay.com/get/g165043775bf9e7f32aa5020d33fcea5fd4220322e72eeff384cee1562ab118dc9ff61eb25207852de5988d3e41a3240c3d00118d583328efb63dd1a478e4c08a7b36044003c492606424060cf751c6ee_1280.jpg?attachment=",
]

NEGATIVE_URLS = [
    "https://pixabay.com/get/g8ec7ba83d2c8085305333a6bfedf630139835aa8cd5661fa48d943a039be1e35d08cc745e2264a12d8b419eefdee7621d279096fd7838dc7f7862d9cbeb39b8cbe4eff4d38cfcc9470821db1a3c1060b_1920.jpg?attachment=",
]
# ----------------------------


def download_images(urls, target_dir):
    Path(target_dir).mkdir(parents=True, exist_ok=True)

    for i, url in enumerate(urls):
        try:
            print(f"Downloading {url}...")
            response = requests.get(url, stream=True, timeout=15)
            response.raise_for_status()

            # Determine extension
            ext = ".jpg"
            if "png" in url.lower():
                ext = ".png"

            filename = f"ref_{i + 1}{ext}"
            filepath = os.path.join(target_dir, filename)

            with open(filepath, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Saved to {filepath}")

        except Exception as e:
            print(f"Failed to download {url}: {e}")


if __name__ == "__main__":
    base_dir = Path(__file__).parent.parent

    print("Populating Positive References...")
    download_images(POSITIVE_URLS, base_dir / "data/references/positive")

    print("\nPopulating Negative References...")
    download_images(NEGATIVE_URLS, base_dir / "data/references/negative")

    print("\nDone! You can now run the benchmarking script.")
