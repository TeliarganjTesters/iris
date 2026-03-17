"""
Synchronous storage helper for Celery workers.
Workers can't use the async DatabaseStorage, so this provides
a sync version of the 'get' operation to load media file bytes.
"""
import os
import uuid
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session
from loguru import logger
import boto3
import botocore

from models import MediaFile


def get_media_bytes(db: Session, file_identifier: str) -> tuple[bytes, str] | None:
    """
    Load raw file bytes either from B2 Object Storage or Database fallback.
    `file_identifier` can be a B2 storage key or a MediaFile UUID.
    """
    endpoint_url = os.getenv("B2_ENDPOINT_URL")
    access_key = os.getenv("B2_ACCESS_KEY_ID")
    secret_key = os.getenv("B2_APPLICATION_KEY")
    bucket_name = os.getenv("B2_BUCKET_NAME")

    # If it looks like a DB UUID, try DB first (fallback for old data)
    try:
        if file_identifier and len(file_identifier) == 36:
            file_uuid = uuid.UUID(file_identifier)
            result = db.execute(select(MediaFile).where(MediaFile.id == file_uuid))
            media_file = result.scalar_one_or_none()
            if media_file is not None:
                return (media_file.data, media_file.content_type)
    except ValueError:
        pass

    # Otherwise fetch from B2
    if endpoint_url and access_key and secret_key and bucket_name:
        try:
            from botocore.config import Config
            s3 = boto3.client(
                's3',
                endpoint_url=endpoint_url,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                config=Config(signature_version='s3v4')
            )
            response = s3.get_object(Bucket=bucket_name, Key=file_identifier)
            body = response['Body'].read()
            content_type = response.get('ContentType', 'application/octet-stream')
            return body, content_type
        except botocore.exceptions.ClientError as e:
            logger.error(f"Error retrieving {file_identifier} from B2: {e}")
            return None
    
    return None

def sync_save_bytes(content: bytes, content_type: str, original_filename: str) -> str:
    """
    Synchronously upload bytes to B2 and return the storage key.
    Intended for background workers extracting video frames.
    """
    endpoint_url = os.getenv("B2_ENDPOINT_URL")
    access_key = os.getenv("B2_ACCESS_KEY_ID")
    secret_key = os.getenv("B2_APPLICATION_KEY")
    bucket_name = os.getenv("B2_BUCKET_NAME")
    
    ext = ""
    if "." in original_filename:
        ext = f".{original_filename.split('.')[-1]}"
    file_key = f"{uuid.uuid4()}{ext}"

    if not all([endpoint_url, access_key, secret_key, bucket_name]):
        raise RuntimeError("B2 configuration is missing, cannot upload frame.")

    from botocore.config import Config
    s3 = boto3.client(
        's3',
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version='s3v4')
    )
    s3.put_object(
        Bucket=bucket_name,
        Key=file_key,
        Body=content,
        ContentType=content_type
    )
    return file_key
