"""Launch a self-terminating EC2 instance that runs pipeline/extract_frames.py.

Uploads the current extract_frames.py to s3://BUCKET/runs/<run_id>/, then
starts an Ubuntu 24.04 instance with the cs230-nutrition5k-ec2 instance
profile. The instance writes frames to s3://BUCKET/frames/<size>px/, its log
and summary to s3://BUCKET/runs/<run_id>/, and terminates itself when done.

Examples:
    python infra/launch_extraction.py --limit 10                       # test run
    python infra/launch_extraction.py --instance-type c7i.2xlarge --workers 8 --max-minutes 240
"""

import argparse
import shlex
import time
from pathlib import Path

import boto3

REPO = Path(__file__).resolve().parent.parent
PROFILE = "cs230"
REGION = "us-east-2"
BUCKET = "cs230-nutrition5k-859867728284-us-east-2-an"
INSTANCE_PROFILE = "cs230-nutrition5k-ec2"
UBUNTU_AMI_PARAM = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instance-type", default="c7i.large")
    p.add_argument("--limit", type=int, help="number of dishes (omit for all)")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--frames-per-camera", type=int, default=4)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--max-minutes", type=int, default=60, help="instance shuts down after this no matter what")
    args = p.parse_args()

    session = boto3.Session(profile_name=PROFILE, region_name=REGION)
    s3, ec2, ssm = session.client("s3"), session.client("ec2"), session.client("ssm")
    
    run_id = time.strftime("%Y%m%d-%H%M%S")
    s3.upload_file(str(REPO / "pipeline/extract_frames.py"), BUCKET, f"runs/{run_id}/extract_frames.py")

    extract_args = [
        "--dest", f"s3://{BUCKET}/frames/{args.size}px",
        "--start", str(args.start),
        "--workers", str(args.workers),
        "--frames-per-camera", str(args.frames_per_camera),
        "--size", str(args.size),
    ]
    if args.limit:
        extract_args += ["--limit", str(args.limit)]

    user_data = (REPO / "infra/extraction_user_data.sh").read_text()
    for key, value in {
        "__REGION__": REGION,
        "__BUCKET__": BUCKET,
        "__RUN_ID__": run_id,
        "__MAX_MINUTES__": str(args.max_minutes),
        "__ARGS__": shlex.join(extract_args),
    }.items():
        user_data = user_data.replace(key, value)

    ami = ssm.get_parameter(Name=UBUNTU_AMI_PARAM)["Parameter"]["Value"]
    tags = [{"Key": "project", "Value": "cs230-nutrition5k"}, {"Key": "Name", "Value": f"extract-{run_id}"}]
    resp = ec2.run_instances(
        ImageId=ami,
        InstanceType=args.instance_type,
        MinCount=1,
        MaxCount=1,
        IamInstanceProfile={"Name": INSTANCE_PROFILE},
        UserData=user_data,
        InstanceInitiatedShutdownBehavior="terminate",
        MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
        BlockDeviceMappings=[{
            "DeviceName": "/dev/sda1",
            "Ebs": {"VolumeSize": 20, "VolumeType": "gp3", "Encrypted": True, "DeleteOnTermination": True},
        }],
        TagSpecifications=[{"ResourceType": "instance", "Tags": tags}, {"ResourceType": "volume", "Tags": tags}],
    )
    instance_id = resp["Instances"][0]["InstanceId"]
    print(f"run_id:   {run_id}")
    print(f"instance: {instance_id} ({args.instance_type})")
    print(f"frames:   s3://{BUCKET}/frames/{args.size}px/")
    print(f"log:      s3://{BUCKET}/runs/{run_id}/extraction.log")
    print(f"summary:  s3://{BUCKET}/runs/{run_id}/summary.json")


if __name__ == "__main__":
    main()
