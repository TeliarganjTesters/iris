from fastapi import FastAPI

app = FastAPI(
    title="Iris API",
    description="Image Recognition and Indexing Service",
    version="0.1.0"
)


@app.get("/health")
async def health_check():
    """Health check endpoint to verify the API is running."""
    return {"status": "healthy", "message": "Iris API is up and running"}


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Iris API",
        "version": "0.1.0",
        "docs": "/docs"
    }
