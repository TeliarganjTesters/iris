from fastapi import FastAPI

from core.lifespan import lifespan
from routers import auth, general, media, images, videos, search, feed, memories, duplicates

app = FastAPI(
    title="Iris API",
    description="Image Recognition and Indexing Service",
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(auth.router)
app.include_router(general.router)
app.include_router(media.router)
app.include_router(images.router)
app.include_router(videos.router)
app.include_router(search.router)

app.include_router(feed.router)
app.include_router(memories.router)
app.include_router(duplicates.router)

