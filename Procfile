web:     python -m uvicorn main:app --reload
worker:  python -m celery -A celery_app worker --loglevel=info --pool=solo --concurrency=1
flower:  python -m celery -A celery_app flower --port=5555
