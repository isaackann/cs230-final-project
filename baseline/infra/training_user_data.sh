#!/bin/bash
# boot script for a one shot training run on a gpu instance (deep learning ami, ubuntu 24.04)
# launch_training.py fills in the __PLACEHOLDERS__
# runs the command, uploads results + log to s3, then shuts down (shutdown = terminate)
set -xo pipefail
exec > >(tee /var/log/training.log) 2>&1

export AWS_DEFAULT_REGION=__REGION__
BUCKET=__BUCKET__
RUN_ID=__RUN_ID__
WORK=/opt/work

# hard cap on how long the instance can live, in case something hangs
shutdown -h +__MAX_MINUTES__

# always upload log + results and then stop, even if training crashed
finish() {
  aws s3 cp /var/log/training.log s3://$BUCKET/runs/$RUN_ID/training.log || true
  aws s3 sync $WORK/code/runs s3://$BUCKET/runs/$RUN_ID/results --only-show-errors || true
  shutdown -h now
}
trap finish EXIT

mkdir -p $WORK/data $WORK/code

# data (frames, index, metadata) from our bucket, skip old run folders
aws s3 sync s3://$BUCKET/ $WORK/data --exclude "runs/*" --only-show-errors

# my code + isaacs dataset.py
aws s3 cp s3://$BUCKET/runs/$RUN_ID/code.tgz $WORK/code.tgz
tar -xzf $WORK/code.tgz -C $WORK/code

# the deep learning ami keeps pytorch in a venv, use it if its there
if [ -f /opt/pytorch/bin/activate ]; then
  source /opt/pytorch/bin/activate
fi
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, 'cuda', torch.cuda.is_available())"
pip install -q tensorboard pandas matplotlib || true
nvidia-smi || true

cd $WORK/code

# save results to s3 every 5 min so an early stop doesnt lose everything
( while true; do sleep 300; aws s3 sync $WORK/code/runs s3://$BUCKET/runs/$RUN_ID/results --only-show-errors || true; done ) &

python __COMMAND__
echo "training command exited with $?"
python summarize_runs.py --runs_dir runs || true
