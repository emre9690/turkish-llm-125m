# One on-demand A10G training run

These scripts create **one** `g5.xlarge` in the caller's AWS account. They do
not run automatically. From a full checkout of merged `main`, use Bash,
current **AWS CLI v2**, `jq`, Python 3, Git, curl, and OpenSSH on Linux. Use a
region with a default VPC and a public default subnet offering `g5.xlarge`.
Check **Running On-Demand G and VT instances** in Service Quotas first: this
instance needs at least **4 vCPUs** of quota. The default region is
`us-east-1`; set `AWS_REGION` to override it.

## Cost and cutoff

The approved cap is **$100** by default. Use `--max-usd` to set a lower cap
(greater than $7). The launcher queries the AWS Pricing API for regional
Linux On-Demand `g5.xlarge` and gp3 prices. If pricing is unavailable, it can
use only the documented rates below; it refuses to launch in any other region.

| Fallback region | g5.xlarge per hour | gp3 per GB-month |
| --- | ---: | ---: |
| `us-east-1` | $1.006 | $0.08 |
| `eu-central-1` (Frankfurt) | [$1.258][frankfurt-ec2] | [$0.0952][frankfurt-gp3] |

[frankfurt-ec2]: https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/EU%20%28Frankfurt%29/Linux/index.json
[frankfurt-gp3]: https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/eu-central-1/index.csv

The deadline includes the 200 GiB gp3 root disk (using a conservative 28-day
month), public IPv4 at $0.005/hour, and a fixed $7 reserve for other charges
and margin. This gives **about 90 hours from launch** in `us-east-1` and
**72 hours in `eu-central-1`**, including setup and data preparation. The
unmeasured A10G training estimate is 18–23 hours before data preparation.
The absolute cutoff is kept in the private run prefix: a replacement never
starts a fresh budget clock.

A persistent in-instance timer and an independent EventBridge Scheduler
termination target enforce the deadline;
the latter is scheduled two minutes earlier to allow for Scheduler's minute
precision. If the external watchdog cannot be confirmed after launch, the
launcher immediately requests termination. If AWS also refuses that request,
it prints the instance ID for immediate manual termination.

The cutoff is an operational control, **not an AWS billing guarantee**.
Confirm rates and watch incurred charges for taxes, transfer and retained S3
artifacts, which still incur charges after termination. The launcher also
tries to create a monthly AWS Budget filtered on
`project=turkish-llm-125m` at the same dollar amount. Enable the `project`
cost allocation tag in Billing and set `BUDGET_ALERT_EMAIL` to a recipient
to receive an actual-spend email notification; with no recipient, only the
budget is created. The alert is advisory, can lag, and does not terminate
the instance. Missing billing permissions do not block launch.

## IAM permissions

The caller's permissions must cover these operations (scope to the project
resources wherever the AWS API supports it):

- **SSM:** `GetParameter` for the public DLAMI parameter. **EC2:** describe
  images, VPCs, subnets, type offerings, groups, keys and instances; create,
  tag, and delete the security group and key pair; authorize its SSH ingress;
  run, tag and terminate the instance and attached resources.
- **S3:** create the account/region bucket; check its owner, list objects,
  get/put bucket tags and block public access; get/put objects and abort
  multipart uploads. Optional bucket deletion also requires
  `GetBucketVersioning`, `DeleteObject` and `DeleteBucket`.
- **IAM:** get, create, tag and delete the per-run IAM roles and instance
  profile; list attached and inline role policies; put/delete their inline
  policies; add/remove the EC2 role from the profile; and `PassRole` on the
  two per-run roles for EC2 and EventBridge Scheduler respectively.
- **EventBridge Scheduler:** get, create, tag and delete the schedule group,
  list its tags, and create the one-time schedule. The EC2 role can only
  list, read and write its own S3 run prefix. The scheduler role can only
  request termination of correctly tagged instances for that run.
- **Optional:** `pricing:GetProducts` for live prices and AWS Budgets
  permissions to create budgets, notifications, and subscribers.

Provisioned resources use the `project=turkish-llm-125m` tag. Scheduler
supports tags on the schedule group rather than on individual schedules.

## Launch and monitor

Provide credentials through your environment using your normal secure process
(`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_SESSION_TOKEN` for
temporary credentials). These are **not** copied to the instance. Set
`SSH_PUBLIC_KEY` to an existing OpenSSH **public** key path; SSH is restricted
to your current public IPv4 address. Do not commit credentials or private keys.

```sh
export AWS_REGION=us-east-1
export SSH_PUBLIC_KEY="$HOME/.ssh/id_ed25519.pub"
# Optional: export BUDGET_ALERT_EMAIL=your-confirmed-address
bash aws/launch.sh a10g-001 --launch --max-usd 100
bash aws/status.sh a10g-001
# Optional: ssh ubuntu@PUBLIC_IP
```

The launcher resolves the AWS Ubuntu 22.04 NVIDIA Base GPU AMI through SSM,
uses a 200 GiB encrypted gp3 root disk deleted on termination, and prints
the instance ID, published IPv4 address and artifact URL. If GitHub permits
anonymous access, the instance clones `main` and checks out the same commit
as the launcher. Otherwise the launcher stages a Git archive of that
committed source to the private run prefix; the instance does not need
GitHub credentials.

If EC2 rejects a subnet with `InsufficientInstanceCapacity` or `Unsupported`,
the launcher tries the next public default subnet that offers `g5.xlarge`.
An ambiguous response stops the launch and triggers a lookup for cleanup
instead of trying another subnet. Retrying a failed launch with the same
run ID keeps the original deadline.

Bootstrap pins the measured FineWeb-2 Turkish revision, prepares 2.5B train
tokens, and starts single-GPU BF16 training with microbatch 8 and accumulation
8 (65,536 tokens/update). Data is prepared on EC2 and synced before training.
The log and latest complete checkpoint are copied to S3 approximately every
minute once the AWS CLI is ready; the bootstrap syncs the final log before
shutting down. Systems can shut down before the newest checkpoint upload
finishes, so the resumable S3 checkpoint can lag behind the log. A completed
run also uploads `model.pt` (no optimizer), `tokenizer.json` and `sample.txt`.
If there is no S3 log yet, inspect `/var/log/cloud-init-output.log` on the
instance for early startup failures.

If a **separately approved** replacement is needed, use the same run ID and
commit with `LAUNCH_ATTEMPT=2` (increment for each subsequent replacement).
The script rejects a run with an active instance. The replacement restores
the stored tokenizer, prepared data and latest checkpoint and resumes only
if the recorded plan and cap match and time remains before the original
deadline. There is no automatic restart.

```sh
bash aws/teardown.sh a10g-001
# Destructive: also remove the bucket and this run's artifacts.
bash aws/teardown.sh a10g-001 --delete-bucket
```

Teardown terminates any remaining instance for that run and removes its key
pair, security group, IAM profile/roles and scheduler group. The shared
account/region bucket is kept by default. Deletion is refused if any other
run has stored objects or the bucket uses versioning.

## Offline verification

From the project root with training dependencies installed:

```sh
shellcheck -x aws/*.sh
python -m unittest discover -s aws -v
```

Tests stub AWS and run a tiny CPU tokenizer-to-sample job, then restore it
from the fake S3 bucket. They also check the launch budget guard, instance
count and termination fallback when the external watchdog fails.
