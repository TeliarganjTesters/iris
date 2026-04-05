"""
Upload Test Dataset to IRIS API
================================
Uploads every media file from iris-test-dataset to the running IRIS server,
one file at a time (images first, then videos).

After each upload, the script polls the processing status every 2 seconds
until the file is fully processed (status = 'completed' or 'failed')
before starting the next upload.

Produces two log files:
  1. upload_log_YYYYMMDD_HHMMSS.csv         — per-file upload & processing results
  2. performance_log_YYYYMMDD_HHMMSS.csv     — per-file system metrics (CPU, RAM, latency)

Usage:
    python scripts/upload_test_dataset.py <JWT_TOKEN>
    python scripts/upload_test_dataset.py <JWT_TOKEN> --base-url http://localhost:8000
    python scripts/upload_test_dataset.py <JWT_TOKEN> --poll-interval 5
"""

import argparse
import csv
import json
import mimetypes
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
import requests

# ── Configuration ───────────────────────────────────────────────────
DATASET_ROOT = Path(__file__).resolve().parent.parent / "iris-test-dataset" / "iris-test-dataset"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv"}

TERMINAL_STATUSES = {"completed", "failed"}


# ── ANSI colors ─────────────────────────────────────────────────────
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


# ── System metrics helpers ──────────────────────────────────────────

def get_system_snapshot() -> dict:
    """Capture a point-in-time snapshot of CPU, memory, and disk I/O."""
    mem = psutil.virtual_memory()
    disk = psutil.disk_io_counters()
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_used_mb": round(mem.used / (1024 * 1024), 1),
        "ram_total_mb": round(mem.total / (1024 * 1024), 1),
        "ram_percent": mem.percent,
        "disk_read_mb": round(disk.read_bytes / (1024 * 1024), 1) if disk else 0,
        "disk_write_mb": round(disk.write_bytes / (1024 * 1024), 1) if disk else 0,
    }


def compute_delta_disk(before: dict, after: dict) -> dict:
    """Compute disk I/O delta between two snapshots."""
    return {
        "disk_read_delta_mb": round(after["disk_read_mb"] - before["disk_read_mb"], 2),
        "disk_write_delta_mb": round(after["disk_write_mb"] - before["disk_write_mb"], 2),
    }


# ── File discovery ──────────────────────────────────────────────────

def discover_media_files(root: Path):
    """
    Walk the dataset directory and return two sorted lists:
      (image_files, video_files)
    """
    images, videos = [], []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                images.append(fpath)
            elif ext in VIDEO_EXTENSIONS:
                videos.append(fpath)
    images.sort()
    videos.sort()
    return images, videos


def guess_content_type(filepath: Path) -> str:
    mime, _ = mimetypes.guess_type(str(filepath))
    return mime or "application/octet-stream"


# ── Polling ─────────────────────────────────────────────────────────

def poll_processing_status(
    media_id: str,
    category: str,
    base_url: str,
    jwt_token: str,
    poll_interval: float = 2.0,
    max_polls: int = 300,
) -> dict:
    """
    Poll GET /images/{id} or GET /videos/{id} until processing_status
    reaches a terminal state ('completed' or 'failed').

    Also captures system metrics during each poll cycle.

    Returns dict with:
        final_status, poll_count, poll_seconds, peak_cpu, peak_ram_percent,
        avg_cpu, poll_latencies
    """
    endpoint = "/images" if category == "image" else "/videos"
    url = f"{base_url.rstrip('/')}{endpoint}/{media_id}"
    headers = {"Authorization": f"Bearer {jwt_token}"}

    poll_count = 0
    start = time.time()
    cpu_readings = []
    ram_readings = []
    poll_latencies = []  # TTFB for each poll request

    while poll_count < max_polls:
        time.sleep(poll_interval)
        poll_count += 1

        # Capture system state during processing
        snap = get_system_snapshot()
        cpu_readings.append(snap["cpu_percent"])
        ram_readings.append(snap["ram_percent"])

        try:
            req_start = time.time()
            resp = requests.get(url, headers=headers, timeout=30)
            poll_ttfb = round((time.time() - req_start) * 1000, 1)  # ms
            poll_latencies.append(poll_ttfb)

            if resp.status_code == 200:
                body = resp.json()
                status = body.get("processing_status", "")
                elapsed = round(time.time() - start, 1)
                print(
                    f"           {YELLOW}⟳ Poll #{poll_count}: "
                    f"status={status}  CPU={snap['cpu_percent']:.0f}%  "
                    f"RAM={snap['ram_percent']:.0f}%  ({elapsed}s){RESET}",
                    end="\r",
                )
                if status in TERMINAL_STATUSES:
                    print(" " * 120, end="\r")
                    color = GREEN if status == "completed" else RED
                    print(
                        f"           {color}⦿ Processing {status} "
                        f"(polled {poll_count}x, {elapsed}s, "
                        f"peak CPU {max(cpu_readings):.0f}%){RESET}"
                    )
                    return {
                        "final_status": status,
                        "poll_count": poll_count,
                        "poll_seconds": elapsed,
                        "peak_cpu": max(cpu_readings) if cpu_readings else 0,
                        "avg_cpu": round(sum(cpu_readings) / len(cpu_readings), 1) if cpu_readings else 0,
                        "peak_ram_percent": max(ram_readings) if ram_readings else 0,
                        "avg_ram_percent": round(sum(ram_readings) / len(ram_readings), 1) if ram_readings else 0,
                        "avg_poll_latency_ms": round(sum(poll_latencies) / len(poll_latencies), 1) if poll_latencies else 0,
                    }
            else:
                elapsed = round(time.time() - start, 1)
                print(
                    f"           {RED}⟳ Poll #{poll_count}: "
                    f"HTTP {resp.status_code} ({elapsed}s elapsed){RESET}",
                    end="\r",
                )
        except Exception as e:
            elapsed = round(time.time() - start, 1)
            print(
                f"           {RED}⟳ Poll #{poll_count}: "
                f"error: {str(e)[:50]} ({elapsed}s){RESET}",
                end="\r",
            )

    # Timed out
    elapsed = round(time.time() - start, 1)
    print(" " * 120, end="\r")
    print(
        f"           {YELLOW}⚠ Polling timed out after {poll_count} polls ({elapsed}s). "
        f"Continuing with next file.{RESET}"
    )
    return {
        "final_status": "poll_timeout",
        "poll_count": poll_count,
        "poll_seconds": elapsed,
        "peak_cpu": max(cpu_readings) if cpu_readings else 0,
        "avg_cpu": round(sum(cpu_readings) / len(cpu_readings), 1) if cpu_readings else 0,
        "peak_ram_percent": max(ram_readings) if ram_readings else 0,
        "avg_ram_percent": round(sum(ram_readings) / len(ram_readings), 1) if ram_readings else 0,
        "avg_poll_latency_ms": round(sum(poll_latencies) / len(poll_latencies), 1) if poll_latencies else 0,
    }


# ── Upload ──────────────────────────────────────────────────────────

def upload_file(filepath: Path, endpoint: str, base_url: str, jwt_token: str, timeout: int = 120) -> dict:
    """
    Upload a single file to the IRIS API.
    Measures upload latency (TTFB) and captures system state before/after.
    """
    relative_path = str(filepath.relative_to(DATASET_ROOT))
    ext = filepath.suffix.lower()
    category = "image" if ext in IMAGE_EXTENSIONS else "video"
    file_size_bytes = filepath.stat().st_size

    url = f"{base_url.rstrip('/')}{endpoint}"
    headers = {"Authorization": f"Bearer {jwt_token}"}
    content_type = guess_content_type(filepath)

    result = {
        "filename": filepath.name,
        "category": category,
        "relative_path": relative_path,
        "file_size_bytes": file_size_bytes,
        "file_size_mb": round(file_size_bytes / (1024 * 1024), 2),
        "status": "",
        "status_code": "",
        "media_id": "",
        "detail": "",
        "upload_seconds": "",
        "upload_ttfb_ms": "",
        "processing_status": "",
        "poll_count": "",
        "poll_seconds": "",
    }

    # System snapshot before upload
    sys_before = get_system_snapshot()

    start = time.time()
    try:
        with open(filepath, "rb") as f:
            files = {"file": (filepath.name, f, content_type)}
            resp = requests.post(url, headers=headers, files=files, timeout=timeout)

        elapsed = round(time.time() - start, 2)
        ttfb_ms = round(resp.elapsed.total_seconds() * 1000, 1)  # requests tracks TTFB
        result["upload_seconds"] = elapsed
        result["upload_ttfb_ms"] = ttfb_ms
        result["status_code"] = resp.status_code

        if resp.status_code in (200, 201, 202):
            result["status"] = "SUCCESS"
            try:
                body = resp.json()
                result["media_id"] = body.get("id") or body.get("video_id", "")
            except Exception:
                pass
        else:
            result["status"] = "FAILURE"
            try:
                body = resp.json()
                result["detail"] = body.get("detail", resp.text[:200])
            except Exception:
                result["detail"] = resp.text[:200]

    except requests.exceptions.Timeout:
        result["status"] = "FAILURE"
        result["detail"] = "Request timed out"
        result["upload_seconds"] = round(time.time() - start, 2)
    except requests.exceptions.ConnectionError:
        result["status"] = "FAILURE"
        result["detail"] = "Connection refused — is the server running?"
        result["upload_seconds"] = round(time.time() - start, 2)
    except Exception as e:
        result["status"] = "FAILURE"
        result["detail"] = str(e)[:200]
        result["upload_seconds"] = round(time.time() - start, 2)

    # System snapshot after upload
    sys_after = get_system_snapshot()
    disk_delta = compute_delta_disk(sys_before, sys_after)

    result["_sys_before"] = sys_before
    result["_sys_after"] = sys_after
    result["_disk_delta"] = disk_delta

    return result


# ── Pretty printing ─────────────────────────────────────────────────

def print_banner():
    print(f"""
{CYAN}{BOLD}╔══════════════════════════════════════════════════════════╗
║  IRIS Test Dataset Uploader  (with performance logging) ║
╚══════════════════════════════════════════════════════════╝{RESET}
""")


def print_result(index: int, total: int, result: dict):
    status_color = GREEN if result["status"] == "SUCCESS" else RED
    status_icon = "✓" if result["status"] == "SUCCESS" else "✗"

    print(
        f"  [{index:>3}/{total}] {status_color}{status_icon} {result['status']:<7}{RESET} "
        f"│ {result['relative_path']:<58} "
        f"│ {result['file_size_mb']:>5}MB "
        f"│ {result['status_code']} "
        f"│ {result['upload_seconds']}s"
    )
    if result["status"] == "FAILURE" and result["detail"]:
        print(f"           {RED}└─ {result['detail']}{RESET}")


# ── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Upload every media file from iris-test-dataset to the IRIS API."
    )
    parser.add_argument("jwt", help="JWT token for authentication")
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Base URL of the IRIS API server (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Seconds between processing status polls (default: 2.0)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="HTTP request timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--max-polls",
        type=int,
        default=300,
        help="Max polls before giving up on processing (default: 300 = ~10 min at 2s)",
    )
    args = parser.parse_args()

    # Prime the CPU percent counter (first call always returns 0)
    psutil.cpu_percent(interval=None)

    print_banner()

    # ── Discover files ──────────────────────────────────────────────
    if not DATASET_ROOT.exists():
        print(f"{RED}ERROR: Dataset directory not found: {DATASET_ROOT}{RESET}")
        sys.exit(1)

    images, videos = discover_media_files(DATASET_ROOT)
    total_images = len(images)
    total_videos = len(videos)
    total_files = total_images + total_videos

    # Baseline system snapshot
    baseline = get_system_snapshot()

    print(f"  {BOLD}Dataset root:{RESET}    {DATASET_ROOT}")
    print(f"  {BOLD}API server:{RESET}      {args.base_url}")
    print(f"  {BOLD}Images found:{RESET}    {total_images}")
    print(f"  {BOLD}Videos found:{RESET}    {total_videos}")
    print(f"  {BOLD}Total files:{RESET}     {total_files}")
    print(f"  {BOLD}Poll interval:{RESET}   {args.poll_interval}s")
    print(f"  {BOLD}System RAM:{RESET}      {baseline['ram_total_mb']:.0f} MB "
          f"({baseline['ram_percent']:.0f}% used)")
    print(f"  {BOLD}CPU (baseline):{RESET}  {baseline['cpu_percent']:.0f}%")
    print()

    if total_files == 0:
        print(f"{YELLOW}No media files found. Exiting.{RESET}")
        sys.exit(0)

    # ── Prepare log files ───────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_root = Path(__file__).resolve().parent.parent

    upload_log_path = project_root / f"upload_log_{timestamp}.csv"
    perf_log_path = project_root / f"performance_log_{timestamp}.csv"

    upload_fields = [
        "index", "filename", "category", "relative_path", "file_size_mb",
        "status", "status_code", "media_id",
        "processing_status", "upload_seconds", "poll_count", "poll_seconds",
        "detail",
    ]

    perf_fields = [
        "index", "filename", "category", "file_size_mb",
        # Upload latency
        "upload_seconds", "upload_ttfb_ms",
        # Processing latency
        "processing_seconds", "processing_status",
        # Total end-to-end time (upload + processing)
        "total_e2e_seconds",
        # CPU during processing
        "peak_cpu_percent", "avg_cpu_percent",
        # RAM during processing
        "peak_ram_percent", "avg_ram_percent",
        # Disk I/O during upload
        "disk_read_delta_mb", "disk_write_delta_mb",
        # Poll request latency
        "avg_poll_latency_ms",
        # Throughput
        "upload_throughput_mbps",
    ]

    success_count = 0
    failure_count = 0
    processing_completed = 0
    processing_failed = 0
    all_results = []
    all_perf = []
    batch_start_time = time.time()

    with (
        open(upload_log_path, "w", newline="", encoding="utf-8") as upload_csv,
        open(perf_log_path, "w", newline="", encoding="utf-8") as perf_csv,
    ):
        upload_writer = csv.DictWriter(upload_csv, fieldnames=upload_fields)
        upload_writer.writeheader()

        perf_writer = csv.DictWriter(perf_csv, fieldnames=perf_fields)
        perf_writer.writeheader()

        def process_one_file(filepath: Path, endpoint: str, index: int):
            nonlocal success_count, failure_count
            nonlocal processing_completed, processing_failed

            result = upload_file(filepath, endpoint, args.base_url, args.jwt, args.timeout)
            result["index"] = index
            print_result(index, total_files, result)

            # Performance record for this file
            perf = {
                "index": index,
                "filename": result["filename"],
                "category": result["category"],
                "file_size_mb": result["file_size_mb"],
                "upload_seconds": result["upload_seconds"],
                "upload_ttfb_ms": result.get("upload_ttfb_ms", ""),
                "processing_seconds": "",
                "processing_status": "",
                "total_e2e_seconds": "",
                "peak_cpu_percent": "",
                "avg_cpu_percent": "",
                "peak_ram_percent": "",
                "avg_ram_percent": "",
                "disk_read_delta_mb": result.get("_disk_delta", {}).get("disk_read_delta_mb", ""),
                "disk_write_delta_mb": result.get("_disk_delta", {}).get("disk_write_delta_mb", ""),
                "avg_poll_latency_ms": "",
                "upload_throughput_mbps": "",
            }

            # Calculate upload throughput
            if result["upload_seconds"] and result["file_size_mb"]:
                try:
                    throughput = round(
                        (result["file_size_mb"] * 8) / result["upload_seconds"], 2
                    )  # Mbps
                    perf["upload_throughput_mbps"] = throughput
                except (ZeroDivisionError, TypeError):
                    pass

            if result["status"] == "SUCCESS":
                success_count += 1

                # Poll until processing finishes
                if result["media_id"]:
                    poll_result = poll_processing_status(
                        media_id=result["media_id"],
                        category=result["category"],
                        base_url=args.base_url,
                        jwt_token=args.jwt,
                        poll_interval=args.poll_interval,
                        max_polls=args.max_polls,
                    )
                    result["processing_status"] = poll_result["final_status"]
                    result["poll_count"] = poll_result["poll_count"]
                    result["poll_seconds"] = poll_result["poll_seconds"]

                    # Fill performance data
                    perf["processing_seconds"] = poll_result["poll_seconds"]
                    perf["processing_status"] = poll_result["final_status"]
                    perf["peak_cpu_percent"] = poll_result["peak_cpu"]
                    perf["avg_cpu_percent"] = poll_result["avg_cpu"]
                    perf["peak_ram_percent"] = poll_result["peak_ram_percent"]
                    perf["avg_ram_percent"] = poll_result["avg_ram_percent"]
                    perf["avg_poll_latency_ms"] = poll_result["avg_poll_latency_ms"]

                    # Total end-to-end time
                    try:
                        perf["total_e2e_seconds"] = round(
                            float(result["upload_seconds"]) + float(poll_result["poll_seconds"]),
                            2,
                        )
                    except (TypeError, ValueError):
                        pass

                    if poll_result["final_status"] == "completed":
                        processing_completed += 1
                    else:
                        processing_failed += 1
                else:
                    result["processing_status"] = "no_id_returned"
                    perf["processing_status"] = "no_id_returned"
                    processing_failed += 1
            else:
                failure_count += 1
                result["processing_status"] = "upload_failed"
                perf["processing_status"] = "upload_failed"

            # Write to both logs
            upload_writer.writerow({k: result.get(k, "") for k in upload_fields})
            upload_csv.flush()

            perf_writer.writerow({k: perf.get(k, "") for k in perf_fields})
            perf_csv.flush()

            all_results.append(result)
            all_perf.append(perf)

        # ── Phase 1: Upload Images ──────────────────────────────────
        print(f"{CYAN}{BOLD}── Phase 1: Uploading {total_images} Images ──{RESET}")
        print(
            f"  {'#':>5}  {'Status':<10} │ {'File':<58} "
            f"│ {'Size':>6} │ {'HTTP':>4} │ Time"
        )
        print(
            f"  {'─'*5}  {'─'*10} │ {'─'*58} "
            f"│ {'─'*6} │ {'─'*4} │ {'─'*10}"
        )

        for i, img_path in enumerate(images, start=1):
            process_one_file(img_path, "/upload/image", index=i)

        print()

        # ── Phase 2: Upload Videos ──────────────────────────────────
        print(f"{CYAN}{BOLD}── Phase 2: Uploading {total_videos} Videos ──{RESET}")
        print(
            f"  {'#':>5}  {'Status':<10} │ {'File':<58} "
            f"│ {'Size':>6} │ {'HTTP':>4} │ Time"
        )
        print(
            f"  {'─'*5}  {'─'*10} │ {'─'*58} "
            f"│ {'─'*6} │ {'─'*4} │ {'─'*10}"
        )

        for j, vid_path in enumerate(videos, start=1):
            process_one_file(vid_path, "/upload/video", index=total_images + j)

    # ── Compute aggregate performance stats ─────────────────────────
    batch_elapsed = round(time.time() - batch_start_time, 1)

    img_perf = [p for p in all_perf if p["category"] == "image" and p["processing_status"] == "completed"]
    vid_perf = [p for p in all_perf if p["category"] == "video" and p["processing_status"] == "completed"]

    def safe_avg(lst, key):
        vals = []
        for item in lst:
            try:
                vals.append(float(item[key]))
            except (TypeError, ValueError, KeyError):
                pass
        return round(sum(vals) / len(vals), 2) if vals else "N/A"

    avg_img_upload = safe_avg(img_perf, "upload_seconds")
    avg_img_processing = safe_avg(img_perf, "processing_seconds")
    avg_img_e2e = safe_avg(img_perf, "total_e2e_seconds")
    avg_vid_upload = safe_avg(vid_perf, "upload_seconds")
    avg_vid_processing = safe_avg(vid_perf, "processing_seconds")
    avg_vid_e2e = safe_avg(vid_perf, "total_e2e_seconds")

    all_completed = [p for p in all_perf if p["processing_status"] == "completed"]
    avg_peak_cpu = safe_avg(all_completed, "peak_cpu_percent")
    avg_ram = safe_avg(all_completed, "avg_ram_percent")
    avg_upload_ttfb = safe_avg(all_completed, "upload_ttfb_ms")
    avg_poll_lat = safe_avg(all_completed, "avg_poll_latency_ms")

    # ── Summary ─────────────────────────────────────────────────────
    print()
    print(f"{CYAN}{BOLD}╔══════════════════════════════════════════════════════════╗")
    print(f"║                     Upload Summary                       ║")
    print(f"╠══════════════════════════════════════════════════════════╣{RESET}")
    print(f"  {BOLD}Total files:{RESET}               {total_files}")
    print(f"  {GREEN}{BOLD}Upload succeeded:{RESET}          {success_count}")
    print(f"  {RED}{BOLD}Upload failed:{RESET}             {failure_count}")
    print(f"  {GREEN}{BOLD}Processing completed:{RESET}      {processing_completed}")
    print(f"  {RED}{BOLD}Processing failed/timeout:{RESET} {processing_failed}")
    print()

    img_ok   = sum(1 for r in all_results if r["category"] == "image" and r["processing_status"] == "completed")
    img_fail = total_images - img_ok
    vid_ok   = sum(1 for r in all_results if r["category"] == "video" and r["processing_status"] == "completed")
    vid_fail = total_videos - vid_ok

    print(f"  {BOLD}Images:{RESET}  {img_ok} completed  /  {img_fail} failed  (of {total_images})")
    print(f"  {BOLD}Videos:{RESET}  {vid_ok} completed  /  {vid_fail} failed  (of {total_videos})")

    print()
    print(f"{CYAN}{BOLD}╔══════════════════════════════════════════════════════════╗")
    print(f"║                 Performance Summary                      ║")
    print(f"╠══════════════════════════════════════════════════════════╣{RESET}")
    print(f"  {BOLD}Total batch time:{RESET}          {batch_elapsed}s")
    print()
    print(f"  {BOLD}── Latency (averages) ──{RESET}")
    print(f"  Image upload time:         {avg_img_upload}s")
    print(f"  Image processing time:     {avg_img_processing}s")
    print(f"  Image end-to-end:          {avg_img_e2e}s")
    print(f"  Video upload time:         {avg_vid_upload}s")
    print(f"  Video processing time:     {avg_vid_processing}s")
    print(f"  Video end-to-end:          {avg_vid_e2e}s")
    print(f"  Upload TTFB (avg):         {avg_upload_ttfb}ms")
    print(f"  Poll request latency:      {avg_poll_lat}ms")
    print()
    print(f"  {BOLD}── System Resources ──{RESET}")
    print(f"  Avg peak CPU (processing): {avg_peak_cpu}%")
    print(f"  Avg RAM usage:             {avg_ram}%")
    print()
    print(f"  {BOLD}Log files:{RESET}")
    print(f"    Upload log:       {upload_log_path}")
    print(f"    Performance log:  {perf_log_path}")
    print(f"{CYAN}{BOLD}╚══════════════════════════════════════════════════════════╝{RESET}")

    if failure_count > 0 or processing_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
