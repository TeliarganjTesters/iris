# Iris - Image Recognition and Indexing Service

Iris is a robust API built with FastAPI that provides advanced image and video processing, recognition, pattern matching, and indexing capabilities. It leverages machine learning models like YOLOv8, OpenAI's CLIP, and EasyOCR alongside a background task processing system based on Celery and Redis to handle complex media analysis asynchronously.

## Features

- **Media Uploads & Storage**: Secure uploading and management of image and video assets using cloud object storage (Backblaze B2).
- **Background Processing**: Asynchronous handling of heavy ML tasks via Celery and Redis to ensure the API remains responsive.
- **Object Detection**: Integrated with YOLOv8 for identifying objects within media.
- **Semantic Search**: Powered by OpenAI's CLIP model, allowing for text-to-image/video and image-to-image relevance search.
- **Text Extraction**: EasyOCR integration for optical character recognition natively in images.
- **Database Indexing**: PostgreSQL with the `pgvector` extension for efficient vector similarity search.

## File Structure

The project has been refactored to follow a modular structure to maintain scalability and clarity:

```text
iris/
├── core/               # Core application settings and lifespan events
├── models/             # SQLAlchemy database models for PostgreSQL
├── routers/            # FastAPI route handlers segregated by domain
│   ├── auth.py         # Authentication & Authorization routes
│   ├── general.py      # Health checks and utility routes
│   ├── images.py       # Image-specific processing endpoints
│   ├── media.py        # General media upload/administration routes
│   ├── search.py       # Semantic and vector search routes
│   └── videos.py       # Video-specific processing endpoints
├── schemas/            # Pydantic models for request and response validation
├── storage/            # Cloud storage integrations (Backblaze B2)
├── tasks/              # Celery background tasks for async ML processing
├── auth.py             # JWT token handling and authentication utilities
├── celery_app.py       # Celery application initialization and configuration
├── database.py         # Database engine and session setup
├── main.py             # FastAPI application entry point
├── reset_db.py         # Utility script for resetting database schemas
├── start_all.ps1       # Windows PowerShell script to launch all services locally
├── start_all.sh        # Shell script to launch all services for Unix/Linux
├── .env.sample         # Template for required environment variables
└── requirements.txt    # Python dependencies
```

## Prerequisites

- **Python 3.10+**
- **PostgreSQL** (with `pgvector` extension installed)
- **Redis** (for the Celery broker and backend)
- **Backblaze B2** account (or compatible S3-like storage provider)

## Getting Started

### 1. Environment Setup

It is recommended to use a virtual environment. Create and activate it, then install the required dependencies:

```bash
# On Windows:
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configuration

Copy the sample environment file to create your own configuration:

```bash
cp .env.sample .env
```

Ensure the following variables are populated in your `.env` file:
- `CONN_STR` (Your PostgreSQL connection string)
- `JWT_SECRET_KEY` (Secret key for JWT generation)
- `REDIS_URL` (Redis broker url, e.g., `redis://localhost:6379`)
- `B2_*` credentials (Your Backblaze B2 bucket and keys)

### 3. Running the Application

For a local development environment on Windows, you can use the provided PowerShell script which launches the FastAPI server, a Celery worker, and the Flower monitoring dashboard in separate windows:

```bash
.\start_all.ps1
```

*(For Unix/Linux systems, use `./start_all.sh`)*

Alternatively, you can start the individual services manually:

**FastAPI Server:**
```bash
uvicorn main:app --reload
```

**Celery Worker:**
```bash
python -m celery -A celery_app worker --loglevel=info --pool=solo --concurrency=1
```

**Flower Dashboard (Optional - for monitoring background tasks):**
```bash
python -m celery -A celery_app flower --port=5555
```

## API Documentation

Once the FastAPI server is running, interactive API documentation is automatically generated and accessible in your browser:
- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
