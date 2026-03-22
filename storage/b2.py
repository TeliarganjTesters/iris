import os
import uuid
import logging
from typing import Optional

from storage.base import StorageBackend

logger = logging.getLogger(__name__)

# Try importing aioboto3; if it fails, B2Storage won't be usable, but the app can still boot.
try:
    import aioboto3
    import botocore
    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False


class B2Storage(StorageBackend):
    """
    Backblaze B2 (S3-compatible) storage backend using aioboto3.
    """
    def __init__(self):
        if not HAS_BOTO3:
            raise RuntimeError("aioboto3 is not installed. Please install it to use B2Storage.")

        self.endpoint_url = os.getenv("B2_ENDPOINT_URL")
        self.access_key = os.getenv("B2_ACCESS_KEY_ID")
        self.secret_key = os.getenv("B2_APPLICATION_KEY")
        self.bucket_name = os.getenv("B2_BUCKET_NAME")
        
        if not all([self.endpoint_url, self.access_key, self.secret_key, self.bucket_name]):
            raise ValueError("B2 object storage environment variables are missing")

        from botocore.config import Config
        self.boto_config = Config(signature_version='s3v4')
        self.session = aioboto3.Session()

    async def save(self, content: bytes, content_type: str, original_filename: str) -> str:
        ext = ""
        if "." in original_filename:
            ext = f".{original_filename.split('.')[-1]}"
        file_key = f"{uuid.uuid4()}{ext}"
        
        async with self.session.client(
            's3', endpoint_url=self.endpoint_url, aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key, config=self.boto_config
        ) as s3:
            await s3.put_object(
                Bucket=self.bucket_name, Key=file_key, Body=content, ContentType=content_type
            )
        return file_key

    async def get(self, file_id: str) -> Optional[tuple[bytes, str]]:
        # Fetching directly into memory limits scalability, but kept for backward compatibility
        async with self.session.client(
            's3', endpoint_url=self.endpoint_url, aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key, config=self.boto_config
        ) as s3:
            try:
                response = await s3.get_object(Bucket=self.bucket_name, Key=file_id)
                body = await response['Body'].read()
                content_type = response.get('ContentType', 'application/octet-stream')
                return body, content_type
            except botocore.exceptions.ClientError as e:
                logger.error(f"Error retrieving {file_id} from B2: {e}")
                return None

    async def get_url(self, file_id: str) -> Optional[str]:
        # Generate a pre-signed URL valid for 1 hour
        async with self.session.client(
            's3', endpoint_url=self.endpoint_url, aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key, config=self.boto_config
        ) as s3:
            try:
                return await s3.generate_presigned_url(
                    'get_object', Params={'Bucket': self.bucket_name, 'Key': file_id}, ExpiresIn=3600
                )
            except botocore.exceptions.ClientError as e:
                logger.error(f"Error generating URL for {file_id}: {e}")
                return None

    async def delete(self, file_id: str) -> bool:
        async with self.session.client(
            's3', endpoint_url=self.endpoint_url, aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key, config=self.boto_config
        ) as s3:
            try:
                await s3.delete_object(Bucket=self.bucket_name, Key=file_id)
                return True
            except botocore.exceptions.ClientError as e:
                logger.error(f"Error deleting {file_id} from B2: {e}")
                return False
