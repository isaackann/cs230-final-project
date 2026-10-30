# AWS setup

Current state of the AWS project used for the CS230 Nutrition5k pipeline.
Last updated 2026-10-28.

## Project

|                   |                                                                    |
| ----------------- | ------------------------------------------------------------------ |
| Account ID        | `859867728284`                                                     |
| Region            | `us-east-2` (US East, Ohio). The project is locked to this Region. |
| Local CLI profile | `cs230` (`aws login --profile cs230` when the session expires)     |

## Cost controls

**Spend limit: $100/month** (AWS Settings → Billing → Cost by project).
If the project's monthly charges reach it, AWS pauses the project and stops
every resource. The limit counts charges _before_ credits, so usage that
credits pay for still counts toward it. Raise it before a large run.
Recommended early cost control: _Stop new resource launches_ on, _Pause top
cost drivers_ off (it would stop a GPU instance in the middle of training).

**Budget alerts** (AWS Budgets, emailed to the project owner):

| Budget                  | Measures                    | Alerts when                                       |
| ----------------------- | --------------------------- | ------------------------------------------------- |
| `cs230-gross-50`        | Monthly cost before credits | Actual > $50, or forecast > $50                   |
| `cs230-gross-80`        | Monthly cost before credits | Actual > $80 (last warning before the $100 limit) |
| `cs230-out-of-pocket-1` | Monthly cost after credits  | Actual > $1 (something isn't covered by credits)  |

Budget figures update a few times a day, so alerts can arrive hours late.

## GPU quota

New accounts start with 0 vCPU for G instances. Requests filed 2026-10-28:

| Quota (us-east-2)                    | Code         | Requested | Support case      | Status                         |
| ------------------------------------ | ------------ | --------- | ----------------- | ------------------------------ |
| Running On-Demand G and VT instances | `L-DB2E81BA` | 8 vCPU    | `179316131500809` | **Approved 2026-10-29: 8 vCPU** |
| All G and VT Spot Instance Requests  | `L-3819A6DF` | 8 vCPU    | `179316131500762` | Pending (quota still 0)        |

Both were first denied with a generic "ramp up gradually" reply. Both cases were
reopened with a detailed use case and a reduced ask of 4 vCPU each (one
`g5.xlarge`). The on-demand case was then approved for the full 8 vCPU.
Follow the Spot case in the Support Center.

Status: Service Quotas → [Quota request history](https://us-east-2.console.aws.amazon.com/servicequotas/home/requests)
(the Region selector must say US East (Ohio)).

The quota is a vCPU total shared by every G instance type. 8 vCPU allows one
`g5.2xlarge` or two `g5.xlarge`/`g4dn.xlarge`. The plan is `g5.xlarge`
(A10G, 24 GB, ~$1.01/hr on-demand), saving a checkpoint to S3 every epoch.
Until the Spot quota is approved, runs are on-demand. Once it is, Spot
becomes the default (usually well under half the on-demand price), and the
per-epoch checkpoint means an interruption only costs the current epoch.

## S3 bucket

`cs230-nutrition5k-859867728284-us-east-2-an`

- Created in the account-regional namespace (the `-an` suffix), so the name is tied to this account and Region.
- All public access blocked. ACLs disabled. A bucket policy denies any request that doesn't use HTTPS.
- Default encryption SSE-S3 with S3 Bucket Keys. SSE-C uploads blocked.
- Versioning on. A lifecycle rule removes noncurrent versions after 7 days and incomplete multipart uploads after 3 days.
- ABAC on, so tags are managed with `s3control tag-resource` (not `put-bucket-tagging`). Tagged `project=cs230-nutrition5k`.
- Access logging not configured (decided against it for cost; add it if we need an audit trail).

Layout:

```
frames/<size>px/<dish_id>/camera_X_fNNNNN.jpg   extracted frames
frames/<size>px/<dish_id>/manifest.json         per-dish record; marks the dish complete
metadata/...                                    copy of Nutrition5k metadata CSVs and dish_ids/ splits
runs/<run_id>/{extract_frames.py,extraction.log,summary.json}   one folder per EC2 run
```

## IAM

Role and instance profile **`cs230-nutrition5k-ec2`** for pipeline EC2 instances:

- Trust: `ec2.amazonaws.com`.
- Inline policy `nutrition5k-bucket-rw`: `s3:ListBucket` and `s3:GetBucketLocation` on the bucket, and `s3:GetObject`, `s3:PutObject`, `s3:DeleteObject`, `s3:AbortMultipartUpload` on its objects. No access to any other bucket.
- Managed policy `AmazonSSMManagedInstanceCore`, so instances can be reached with Session Manager (no SSH keys, no inbound ports).

Reading the public Nutrition5k dataset needs no AWS permissions (it is a
public Google Cloud Storage bucket read over HTTPS).

## EC2 conventions

- Ubuntu 24.04 AMI resolved at launch from the public SSM parameter.
- IMDSv2 required. Encrypted gp3 root volume deleted on termination.
- Default VPC and default security group (no inbound rules needed).
- Batch jobs set `InstanceInitiatedShutdownBehavior=terminate` and call
  `shutdown` when done, plus a `shutdown -h +N` lifetime cap, so a stuck run
  can't keep billing.
- Everything tagged `project=cs230-nutrition5k`.

## Still to do

- [x] On-demand GPU quota (8 vCPU, 2026-10-29)
- [ ] Spot GPU quota
- [ ] Alarm that stops a GPU instance when it sits idle (before the first GPU launch)
- [ ] GPU training environment (Deep Learning AMI, data loading from S3)
