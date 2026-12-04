# starts a gpu instance that runs one of my commands and then shuts itself down
# based on the extraction launcher in the repo
# 1. zips my .py files + the datasets dataset.py and puts them in the bucket under runs/<run_id>/
# 2. instance syncs the data, runs the command, uploads results to runs/<run_id>/results/
# by default it only PRINTS the plan, add --launch to really start it
#   python3 infra/launch_training.py --cmd "train.py --data isaac --isaac_root {root} --isaac_repo {repo} --epochs 1"
#   python3 infra/launch_training.py --launch --max-minutes 60 --cmd "..."
# ingredient model (model/ at the repo root):
#   python3 infra/launch_training.py --code model --max-minutes 90 --cmd "model/train.py --root {root} --run_name ingr_e40 --epochs 40"
# {root} and {repo} get filled in with the paths on the instance
import argparse
import io
import shlex
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PROFILE = "cs230"
REGION = "us-east-2"
BUCKET = "cs230-nutrition5k-859867728284-us-east-2-an"
INSTANCE_PROFILE = "cs230-nutrition5k-ec2"
AMI_PARAM = "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.9-ubuntu-24.04/latest/ami-id"

# only the gpu types our quota covers (8 vCPU of G instances)
ALLOWED_TYPES = ["g5.xlarge", "g5.2xlarge", "g4dn.xlarge"]

DATA_DIR = "/opt/work/data"
REPO_DIR = "/opt/work/code/isaac_repo"


def make_code_tarball(isaac_repo):
    # all my .py files at the top level + infra is not needed on the instance
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in sorted(PROJECT.glob("*.py")):
            tar.add(str(path), arcname=path.name)
        dataset_py = Path(isaac_repo).expanduser() / "training" / "dataset.py"
        tar.add(str(dataset_py), arcname="isaac_repo/training/dataset.py")
    buf.seek(0)
    return buf


def make_model_tarball():
    # ingredient model: keep the repo layout (model/, model/manifests/, training/dataset.py)
    # so model/data.py finds training/ and the manifests next to itself, and runs/ lands
    # in the code folder that the boot script syncs to s3
    repo = PROJECT.parent
    files = sorted((repo / "model").glob("*.py")) + sorted((repo / "model" / "manifests").glob("*.json"))
    files.append(repo / "training" / "dataset.py")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in files:
            tar.add(str(path), arcname=str(path.relative_to(repo)))
        # the boot script runs summarize_runs.py from the code folder at the end
        tar.add(str(PROJECT / "summarize_runs.py"), arcname="summarize_runs.py")
        tar.add(str(PROJECT / "config.py"), arcname="config.py")  # summarize_runs imports TARGET_NAMES
    buf.seek(0)
    return buf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cmd", required=True, help="python command to run, like 'train.py --epochs 1'")
    p.add_argument("--code", default="baseline", choices=["baseline", "model"],
                   help="baseline: baseline/*.py at the top level; model: the ingredient model, "
                        "run as 'model/train.py --root {root} ...'")
    p.add_argument("--instance-type", default="g5.xlarge", choices=ALLOWED_TYPES)
    p.add_argument("--max-minutes", type=int, default=120, help="instance shuts down after this no matter what")
    p.add_argument("--volume-gb", type=int, default=120)
    p.add_argument("--isaac-repo", default="~/cs230_project")
    p.add_argument("--launch", action="store_true", help="actually start the instance (default is just print)")
    args = p.parse_args()

    run_id = "train-" + time.strftime("%Y%m%d-%H%M%S")
    command = args.cmd.format(root=DATA_DIR, repo=REPO_DIR)

    user_data = (HERE / "training_user_data.sh").read_text()
    for key, value in {
        "__REGION__": REGION,
        "__BUCKET__": BUCKET,
        "__RUN_ID__": run_id,
        "__MAX_MINUTES__": str(args.max_minutes),
        "__COMMAND__": command,
    }.items():
        user_data = user_data.replace(key, value)

    print("run_id:        ", run_id)
    print("instance type: ", args.instance_type, "(on demand)")
    print("max lifetime:  ", args.max_minutes, "minutes, then it shuts down no matter what")
    print("command:       python", command)
    print("results:        s3://%s/runs/%s/results/" % (BUCKET, run_id))
    print("log:            s3://%s/runs/%s/training.log" % (BUCKET, run_id))

    if not args.launch:
        print("\nDRY RUN, nothing started. add --launch to start it.")
        return

    import boto3
    session = boto3.Session(profile_name=PROFILE, region_name=REGION)
    s3, ec2, ssm = session.client("s3"), session.client("ec2"), session.client("ssm")

    code = make_model_tarball() if args.code == "model" else make_code_tarball(args.isaac_repo)
    s3.upload_fileobj(code, BUCKET, "runs/%s/code.tgz" % run_id)
    ami = ssm.get_parameter(Name=AMI_PARAM)["Parameter"]["Value"]

    tags = [{"Key": "project", "Value": "cs230-nutrition5k"}, {"Key": "Name", "Value": run_id}]
    # gpu capacity runs out per availability zone, so try each zone's default subnet in turn
    from botocore.exceptions import ClientError
    subnets = sorted((s["AvailabilityZone"], s["SubnetId"]) for s in ec2.describe_subnets(
        Filters=[{"Name": "default-for-az", "Values": ["true"]}])["Subnets"])
    resp = None
    for az, subnet in subnets:
        try:
            resp = launch(ec2, args, ami, user_data, tags, subnet)
            print("\nzone", az)
            break
        except ClientError as e:
            if e.response["Error"]["Code"] != "InsufficientInstanceCapacity":
                raise
            print("no", args.instance_type, "capacity in", az)
    if resp is None:
        raise SystemExit("no capacity in any zone; nothing launched. retry later or try another --instance-type")
    instance_id = resp["Instances"][0]["InstanceId"]
    print("launched", instance_id, "using ami", ami)
    print("stop it early if needed:  aws ec2 terminate-instances --instance-ids", instance_id,
          "--profile cs230 --region us-east-2")


def launch(ec2, args, ami, user_data, tags, subnet):
    return ec2.run_instances(
        SubnetId=subnet,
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
            "Ebs": {"VolumeSize": args.volume_gb, "VolumeType": "gp3", "Encrypted": True,
                    "DeleteOnTermination": True},
        }],
        TagSpecifications=[{"ResourceType": "instance", "Tags": tags},
                           {"ResourceType": "volume", "Tags": tags}],
    )


if __name__ == "__main__":
    main()
