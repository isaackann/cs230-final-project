#!/bin/bash
# EC2 user data for a one-shot frame-extraction run (Ubuntu 24.04).
# launch_extraction.py fills in the __PLACEHOLDERS__. The instance downloads
# pipeline/extract_frames.py from S3, runs it, uploads its log, and shuts down
# (InstanceInitiatedShutdownBehavior=terminate, so shutdown == terminate).
set -euxo pipefail
exec > >(tee /var/log/extraction.log) 2>&1

export AWS_DEFAULT_REGION=__REGION__
BUCKET=__BUCKET__
RUN_ID=__RUN_ID__

# Hard cap on instance lifetime in case anything hangs.
shutdown -h +__MAX_MINUTES__

upload_log_and_stop() {
  python3 -c "import boto3; boto3.client('s3').upload_file('/var/log/extraction.log', '$BUCKET', 'runs/$RUN_ID/extraction.log')" || true
  shutdown -h now
}
trap upload_log_and_stop EXIT

apt-get update -q
DEBIAN_FRONTEND=noninteractive apt-get install -y -q ffmpeg python3-boto3

python3 -c "import boto3; boto3.client('s3').download_file('$BUCKET', 'runs/$RUN_ID/extract_frames.py', '/opt/extract_frames.py')"
cd /tmp
python3 /opt/extract_frames.py --copy-metadata "s3://$BUCKET/metadata" || echo "metadata copy failed"
python3 /opt/extract_frames.py __ARGS__ --summary "s3://$BUCKET/runs/$RUN_ID/summary.json" || echo "extract_frames.py exited with $?"
