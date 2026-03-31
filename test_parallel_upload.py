import argparse
import concurrent.futures
import os
import time
from pathlib import Path

import requests

# Default configuration
BASE_URL = "http://127.0.0.1:8000"
UPLOAD_ENDPOINT = f"{BASE_URL}/upload/image"
SAMPLE_IMAGES_DIR = Path(__file__).parent / "sample_images"

def upload_image(token: str, image_path: Path):
    """Uploads a single image and returns the time taken."""
    headers = {
        "Authorization": f"Bearer {token}"
    }
    
    start_time = time.time()
    try:
        with open(image_path, "rb") as f:
            files = {"file": (image_path.name, f, "image/jpeg")} # Assuming JPEG for simplicity, server checks extension
            response = requests.post(UPLOAD_ENDPOINT, headers=headers, files=files)
            response.raise_for_status()
    except Exception as e:
        print(f"❌ Error uploading {image_path.name}: {e}")
        if isinstance(e, requests.HTTPError) and e.response is not None:
             print(f"Server response: {e.response.text}")
        duration = time.time() - start_time
        return image_path.name, duration, False

    duration = time.time() - start_time
    print(f"✅ Uploaded {image_path.name} in {duration:.2f} seconds")
    return image_path.name, duration, True

def main():
    parser = argparse.ArgumentParser(description="Test parallel image uploads to verify concurrent handling.")
    parser.add_argument("--token", required=True, help="JWT token for authentication")
    parser.add_argument("--url", default=BASE_URL, help=f"Base URL of the server (default: {BASE_URL})")
    args = parser.parse_args()
    
    global UPLOAD_ENDPOINT
    UPLOAD_ENDPOINT = f"{args.url}/upload/image"

    if not SAMPLE_IMAGES_DIR.exists():
        print(f"❌ Error: {SAMPLE_IMAGES_DIR} does not exist.")
        return

    # Get up to 10 images from the folder
    image_paths = list(SAMPLE_IMAGES_DIR.glob("*.*"))[:10]
    
    if not image_paths:
        print(f"❌ Error: No images found in {SAMPLE_IMAGES_DIR}.")
        return

    print(f"Found {len(image_paths)} images to upload. Starting parallel upload test...\n")

    # Start the parallel upload
    overall_start = time.time()
    
    results = []
    # ThreadPoolExecutor is used to send HTTP requests in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(image_paths)) as executor:
        # Submit all tasks
        future_to_image = {executor.submit(upload_image, args.token, img_path): img_path for img_path in image_paths}
        
        # Gather results as they complete
        for future in concurrent.futures.as_completed(future_to_image):
            img_path = future_to_image[future]
            try:
                name, duration, success = future.result()
                results.append((name, duration, success))
            except Exception as exc:
                print(f"❌ {img_path.name} generated an exception: {exc}")

    overall_duration = time.time() - overall_start

    # Calculate statistics
    successful_uploads = [r for r in results if r[2]]
    if not successful_uploads:
        print("\n❌ All uploads failed. Cannot verify concurrency.")
        return

    total_individual_time = sum(r[1] for r in successful_uploads)
    max_individual_time = max(r[1] for r in successful_uploads)
    
    print("\n" + "="*40)
    print("📊 PARALLEL UPLOAD TEST RESULTS")
    print("="*40)
    print(f"Number of parallel requests: {len(results)}")
    print(f"Total time if handled synchronously (sum of individual times): {total_individual_time:.2f} seconds")
    print(f"Slowest single upload: {max_individual_time:.2f} seconds")
    print(f"Actual total wall-clock time: {overall_duration:.2f} seconds\n")

    # Verification Logic
    # If the total overall duration is roughly equal to or slightly higher than the 
    # slowest individual request, rather than the sum of all, then it's handling concurrently.
    if overall_duration < (total_individual_time * 0.7):
        print("✅ CONCLUSION: The server handled the requests in PARALLEL.")
        print("The actual wall-clock time is significantly less than the sum of individual upload times.")
    else:
        print("⚠️ CONCLUSION: The server likely handled the requests SYNCHRONOUSLY.")
        print("The actual wall-clock time is very close to the sum of individual upload times.")
        
if __name__ == "__main__":
    main()
