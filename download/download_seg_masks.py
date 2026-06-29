import boto3
from botocore import UNSIGNED
from botocore.config import Config
import os
from pathlib import Path

def download_file_from_s3(bucket_name, file_key, download_path):
    """
    Download a file from an S3 bucket anonymously.
    """
    if Path(download_path).exists():
        print(f"{download_path} already exists")
        return
    try:
        # Initialize the S3 client with UNSIGNED config
        s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))

        # Download the file
        print(f"Downloading {file_key} from bucket {bucket_name} (Anonymous)...")
        response = s3.list_objects_v2(Bucket=bucket_name, MaxKeys=10)
        s3.download_file(bucket_name, file_key, download_path)
        print(f"File downloaded successfully to {download_path}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    bucket_name = "lin-2023-orion-crc"
    orion_files = [
        "data/CRC01/P37_S29-CRC01-mask.ome.tif",
        "data/CRC02/P37_S30-CRC02-mask.ome.tif",
        "data/CRC03/P37_S31-CRC03-mask.ome.tif",
        "data/CRC04/P37_S32-CRC04-mask.ome.tif",
        "data/CRC05/P37_S33-CRC05-mask.ome.tif",
        "data/CRC06/P37_S34-CRC06-mask.ome.tif",
        "data/CRC07/P37_S35-CRC07-mask.ome.tif",
        "data/CRC08/P37_S57-CRC08-mask.ome.tif",
        "data/CRC09/P37_S37-CRC09-mask.ome.tif",
        "data/CRC10/P37_S38-CRC10-mask.ome.tif",
        "data/CRC11/P37_S43-CRC11-mask.ome.tif",
        "data/CRC12/P37_S44-CRC12-mask.ome.tif",
        "data/CRC13/P37_S45-CRC13-mask.ome.tif",
        "data/CRC14/P37_S46-CRC14-mask.ome.tif",
        "data/CRC15/P37_S47-CRC15-mask.ome.tif",
        "data/CRC16/P37_S48-CRC16-mask.ome.tif",
        "data/CRC17/P37_S49-CRC17-mask.ome.tif",
        "data/CRC18/P37_S50-CRC18-mask.ome.tif",
        "data/CRC19/P37_S51-CRC19-mask.ome.tif",
        "data/CRC20/P37_S52-CRC20-mask.ome.tif",
        "data/CRC21/P37_S58-CRC21-mask.ome.tif",
        "data/CRC22/P37_S59-CRC22-mask.ome.tif",
        "data/CRC23/P37_S60-CRC23-mask.ome.tif",
        "data/CRC24/P37_S61-CRC24-mask.ome.tif",
        "data/CRC25/P37_S62-CRC25-mask.ome.tif",
        "data/CRC26/P37_S63-CRC26-mask.ome.tif",
        "data/CRC27/P37_S64-CRC27-mask.ome.tif",
        "data/CRC28/P37_S65-CRC28-mask.ome.tif",
        "data/CRC29/P37_S66-CRC29-mask.ome.tif",
        "data/CRC30/P37_S67-CRC30-mask.ome.tif",
        "data/CRC31/P37_S74-CRC31-mask.ome.tif",
        "data/CRC32/P37_S75-CRC32-mask.ome.tif",
        "data/CRC33_01/P37_S76_01-CRC33_01-mask.ome.tif",
        "data/CRC33_02/P37_S76_02-CRC33_02-mask.ome.tif",
        "data/CRC34/P37_S77-CRC34-mask.ome.tif",
        "data/CRC35/P37_S78-CRC35-mask.ome.tif",
        "data/CRC36/P37_S79-CRC36-mask.ome.tif",
        "data/CRC37/P37_S80-CRC37-mask.ome.tif",
        "data/CRC38/P37_S81-CRC38-mask.ome.tif",
        "data/CRC39/P37_S82-CRC39-mask.ome.tif",
        "data/CRC40/P37_S83-CRC40-mask.ome.tif"
    ]


    for i in range(len(orion_files)):
        file_key = orion_files[i]
        download_path = f"data/segmentations/CRC{i+1}.ome.tiff"
        download_file_from_s3(bucket_name, file_key, download_path)


    