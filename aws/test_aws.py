import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
AWS = ROOT / "aws"
BUCKET = "turkish-llm-125m-123456789012-us-east-1"
COMMIT = "b" * 40


STUB = r'''
import json
import os
from pathlib import Path
import shutil
import sys
import time

tool = Path(sys.argv[0]).name
args = sys.argv[1:]
cloud = Path(os.environ["STUB_CLOUD"])

def arg(name):
    return args[args.index(name) + 1]

def emit(value):
    if isinstance(value, str):
        print(value)
    else:
        print(json.dumps(value))

def reject(message):
    print(message, file=sys.stderr)
    raise SystemExit(1)

def s3(path):
    return cloud / path.removeprefix("s3://") if path.startswith("s3://") else Path(path)

if tool == "curl":
    if "checkip.amazonaws.com" in args[-1]:
        emit("192.0.2.42")
    else:
        reject("fixture: anonymous GitHub access denied")
elif tool == "git":
    real_git = os.environ.get("STUB_REAL_GIT")
    if "rev-parse" in args:
        if "--show-toplevel" in args:
            if real_git:
                os.execv(real_git, [real_git, *args])
            emit(str(Path.cwd()))
        else:
            emit("false" if "--is-shallow-repository" in args else os.environ["REPO_COMMIT"])
    elif "archive" in args:
        if real_git:
            os.execv(real_git, [real_git, *args])
        emit("fixture archive")
    elif not (set(args) & {"fetch", "merge-base", "diff"}):
        reject(f"Unexpected git call: {args}")
elif tool == "aws":
    if args == ["--version"]:
        emit("aws-cli/2.30.0")
        raise SystemExit()
    if args[:1] == ["--region"]:
        args = args[2:]
    with (cloud / "calls.jsonl").open("a") as log:
        log.write(json.dumps(args) + "\n")
    op = " ".join(args[:2])
    tags = [{"Key": "project", "Value": "turkish-llm-125m"}, {"Key": "run", "Value": "test"}]
    responses = {
        "sts get-caller-identity": {"Account": "123456789012", "Arn": "arn:aws:iam::123456789012:user/test"},
        "ssm get-parameter": "ami-ab12", "ec2 describe-images": "/dev/sda1",
        "ec2 describe-vpcs": "vpc-123", "ec2 describe-instance-type-offerings": ["us-east-1a"],
        "ec2 describe-subnets": [{"AvailabilityZone": "us-east-1a", "SubnetId": "subnet-123"}],
        "ec2 describe-security-groups": [], "ec2 create-security-group": "sg-123",
        "ec2 describe-key-pairs": [], "iam create-instance-profile": {"Roles": []},
        "s3api get-bucket-tagging": {"TagSet": tags},
    }
    subnet_errors = os.environ.get("STUB_SUBNET_ERRORS")
    if subnet_errors is not None:
        responses["ec2 describe-instance-type-offerings"] = ["us-east-1a", "us-east-1b", "us-east-1c"]
        responses["ec2 describe-subnets"] = [
            {"AvailabilityZone": f"us-east-1{zone}", "SubnetId": f"subnet-{zone}"}
            for zone in "dcba"
        ]
    if os.environ.get("STUB_REUSE_RESOURCES"):
        previous = [json.loads(line) for line in (cloud / "calls.jsonl").read_text().splitlines()]
        if op == "iam get-role":
            role = arg("--role-name")
            created = next(call for call in previous if call[:2] == ["iam", "create-role"] and role in call)
            trust = json.loads(created[created.index("--assume-role-policy-document") + 1])
            responses[op] = {"Tags": tags, "AssumeRolePolicyDocument": trust,
                             "Arn": "arn:aws:iam::123456789012:role/" + role}
        if op == "ec2 describe-key-pairs":
            imported = next(call for call in previous if call[:2] == ["ec2", "import-key-pair"])
            fingerprint = imported[imported.index("--tag-specifications") + 1].split("ssh-sha256,Value=")[1][:-2]
            responses[op] = [{"Tags": tags + [{"Key": "ssh-sha256", "Value": fingerprint}]}]
        responses.update({
            "s3api head-bucket": {}, "scheduler get-schedule-group": {},
            "scheduler list-tags-for-resource": {"Tags": tags},
            "iam list-attached-role-policies": [], "iam list-role-policies": ["training-artifacts"],
            "iam get-instance-profile": {"Tags": tags, "Roles": [{"RoleName": "turkish-llm-125m-us-east-1-test"}]},
            "ec2 describe-security-groups": [{
                "Tags": tags, "GroupId": "sg-123", "IpPermissions": [{
                    "IpProtocol": "tcp", "FromPort": 22, "ToPort": 22,
                    "IpRanges": [{"CidrIp": "192.0.2.42/32"}],
                }],
            }],
        })
    if op in responses:
        emit(responses[op])
    elif op == "ec2 describe-instances":
        if "--instance-ids" in args:
            emit("192.0.2.228")
        elif any(value.startswith("Name=client-token,") for value in args):
            emit([{"InstanceId": "i-123"}] if os.environ.get("STUB_NO_INSTANCE_ID") else [])
        elif os.environ.get("STUB_ACTIVE"):
            emit([{"InstanceId": "i-123", "State": {"Name": "running"}, "LaunchTime": "2026-01-01"}])
        else:
            emit([])
    elif op == "ec2 run-instances":
        subnet = json.loads(arg("--network-interfaces"))[0]["SubnetId"]
        error = json.loads(subnet_errors or "{}").get(subnet)
        if error:
            reject(f"aws: [ERROR]: An error occurred ({error}) when calling the RunInstances operation: fixture")
        (cloud / "user-data").write_bytes(Path(arg("--user-data").removeprefix("file://")).read_bytes())
        emit("None" if os.environ.get("STUB_NO_INSTANCE_ID") else "i-123")
    elif op in {"iam get-role", "iam get-instance-profile"}:
        reject("NoSuchEntity")
    elif op == "iam create-role":
        if "--query" in args:
            emit({"Arn": "arn:aws:iam::123456789012:role/" + arg("--role-name")})
    elif op == "scheduler get-schedule-group":
        reject("ResourceNotFoundException")
    elif op == "scheduler create-schedule":
        if os.environ.get("STUB_NO_SCHEDULER"):
            reject("AccessDeniedException for scheduler")
    elif op == "pricing get-products":
        if os.environ.get("STUB_NO_PRICING"):
            reject("AccessDeniedException for Pricing")
        is_gpu = any("Field=instanceType" in a for a in args)
        dimension = {"unit": "Hrs" if is_gpu else "GB-Mo",
                     "pricePerUnit": {"USD": "1.006" if is_gpu else "0.08"}}
        emit({"PriceList": [json.dumps({"terms": {"OnDemand": {"term": {
            "priceDimensions": {"dimension": dimension},
        }}}})]})
    elif op == "budgets create-budget":
        if os.environ.get("STUB_NO_BUDGETS"):
            reject("AccessDeniedException for Budgets")
    elif op == "s3api head-bucket":
        reject("An error occurred (404) when calling the HeadBucket operation: Not Found")
    elif op == "s3api get-object":
        path = cloud / arg("--bucket") / arg("--key")
        if not path.exists():
            reject("NoSuchKey")
        shutil.copyfile(path, args[-1])
    elif op == "s3api put-object":
        path = cloud / arg("--bucket") / arg("--key")
        if path.exists() and "--if-none-match" in args:
            reject("PreconditionFailed")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(arg("--body"), path)
    elif op == "s3api list-objects-v2":
        prefix = arg("--prefix")
        base = cloud / arg("--bucket")
        keys = [str(path.relative_to(base)) for path in base.rglob("*")
                if path.is_file() and str(path.relative_to(base)).startswith(prefix)]
        emit(keys if arg("--output") == "json" else "\t".join(keys))
    elif op == "s3 cp":
        src, dest = args[2:4]
        target = s3(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        if src == "-":
            target.write_bytes(sys.stdin.buffer.read())
        else:
            shutil.copyfile(s3(src), target)
    elif op == "s3 sync":
        src, dst = map(s3, args[2:4])
        for file in src.rglob("*"):
            rel = file.relative_to(src)
            if file.is_file() and not ("--exclude" in args and str(rel) == arg("--exclude")):
                dest = dst / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dest)
    elif op not in {
        "s3api create-bucket", "s3api put-bucket-tagging", "s3api put-public-access-block",
        "iam put-role-policy", "iam add-role-to-instance-profile", "iam wait",
        "scheduler create-schedule-group", "ec2 authorize-security-group-ingress",
        "ec2 import-key-pair", "ec2 wait", "ec2 terminate-instances",
    }:
        reject(f"Unexpected AWS call: {args}")
elif tool == "tiny-python":
    script_path = next((arg for arg in args if arg.endswith(".py")), "")
    script = Path(script_path).name
    text_file = os.environ["STUB_TURKISH"]
    if script == "train_tokenizer.py":
        args += ["--text-file", text_file, "--val-fraction", "0.25", "--vocab-size", "350"]
    elif script == "prepare_data.py":
        args += ["--text-file", text_file, "--val-fraction", "0.25", "--tokens", "512",
                 "--val-tokens", "96", "--shard-tokens", "100"]
    elif script == "train.py":
        assert args[args.index("--device") + 1] == "cuda"
        assert args[args.index("--precision") + 1] == "bf16"
        args += ["--device", "cpu", "--precision", "fp32", "--context", "16", "--layers", "1",
                 "--width", "32", "--heads", "4", "--batch-size", "2", "--grad-accum", "2",
                 "--steps", "2", "--warmup-steps", "1", "--log-every", "1"]
        if os.environ.get("STUB_CHECKPOINT_GATE"):
            args += ["--steps", "3", "--save-every", "1"]
            if "--resume" not in args:
                sys.path.insert(0, str(Path(script_path).parent))
                import train
                save = train.save_checkpoint
                gate = Path(os.environ["STUB_CHECKPOINT_GATE"])

                def save_then_crash(path, state):
                    save(path, state)
                    if state["step"] == 2:
                        gate.with_suffix(".done").touch()
                        raise SystemExit(42)
                    deadline = time.monotonic() + 20
                    while not gate.exists() and time.monotonic() < deadline:
                        time.sleep(.01)
                    if not gate.exists():
                        reject("No periodic upload started")

                train.save_checkpoint = save_then_crash
                sys.argv = args[args.index(script_path):]
                train.main()
                raise SystemExit()
    elif script == "sample.py":
        args += ["--device", "cpu", "--max-new-tokens", "2"]
    os.execv(os.environ["STUB_PYTHON"], [os.environ["STUB_PYTHON"], *args])
'''


class AWSOfflineTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.work = Path(self.directory.name)
        self.cloud = self.work / "s3"
        self.cloud.mkdir()
        self.bin = self.work / "bin"
        self.bin.mkdir()
        source = self.bin / "stub"
        source.write_text(f"#!{sys.executable}\n" + STUB, encoding="utf-8")
        source.chmod(0o755)
        for name in ("aws", "git", "curl", "tiny-python"):
            (self.bin / name).symlink_to(source)
        self.env = {
            **os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}",
            "STUB_CLOUD": str(self.cloud), "STUB_PYTHON": sys.executable,
            "STUB_TURKISH": str(self.work / "turkish.txt"), "OMP_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "", "AWS_REGION": "us-east-1",
            "BUCKET": BUCKET, "RUN_PREFIX": "runs/test", "REPO_COMMIT": COMMIT,
            "AWS_ACCESS_KEY_ID": "offline-test-id", "AWS_SECRET_ACCESS_KEY": "offline-test-value",
        }
        for key in ("BUDGET_ALERT_EMAIL", "LAUNCH_ATTEMPT"):
            self.env.pop(key, None)

    def shell(self, *args, **environment):
        return subprocess.run(["bash", *map(str, args)], cwd=ROOT,
                              env={**self.env, **environment}, capture_output=True, text=True)

    def calls(self):
        return [json.loads(line) for line in (self.cloud / "calls.jsonl").read_text().splitlines()]

    def test_frankfurt_pricing_fallback(self):
        command = 'source "$1"; source "$2"; runtime_quote 100.00'
        result = self.shell("-c", command, "test", AWS / "common.sh", AWS / "budget.sh",
                            AWS_REGION="eu-central-1", STUB_NO_PRICING="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("documented eu-central-1 on-demand price fallback", result.stderr)
        quote = json.loads(result.stdout)
        self.assertEqual(quote["hourly"], "1.291334")
        self.assertEqual(quote["seconds"], 259266)

    def test_bootstrap_requires_launcher_configuration(self):
        result = self.shell(AWS / "bootstrap.sh", DEADLINE_UTC="", SOURCE_MODE="")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing launch deadline", result.stderr)
        self.assertFalse((self.cloud / "calls.jsonl").exists())

    def test_successful_bootstrap_uploads_final_log_and_powers_off(self):
        command = """
            source "$1"
            watchdog() { :; }
            apt-get() { :; }
            nvidia-smi() { :; }
            git() { :; }
            python3() {
                mkdir -p "$3/bin"
                ln -s /bin/true "$3/bin/python"
            }
            run_training() { echo 'Training finished'; }
            shutdown() { printf '%s\n' "$*" > "$SHUTDOWN_PATH"; }
            bootstrap "$2"
        """
        local = self.work / "bootstrap"
        shutdown = self.work / "shutdown"
        result = self.shell("-c", command, "test", AWS / "bootstrap.sh", local,
                            DEADLINE_UTC="2099-01-01 00:00:00 UTC", SOURCE_MODE="public",
                            SHUTDOWN_PATH=str(shutdown))
        self.assertEqual(result.returncode, 0, result.stderr + (local / "training.log").read_text())
        self.assertEqual(shutdown.read_text().strip(), "-h now")
        log = self.cloud / BUCKET / "runs/test/training.log"
        self.assertIn("Bootstrap exit: 0", log.read_text())

    def test_launcher_archive_feeds_bootstrap(self):
        key = self.work / "test-key"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        real_git = shutil.which("git")
        self.assertIsNotNone(real_git)
        launch = self.shell(AWS / "launch.sh", "test", "--launch", SSH_PUBLIC_KEY=f"{key}.pub",
                            REPO_COMMIT=commit, STUB_REAL_GIT=real_git)
        self.assertEqual(launch.returncode, 0, launch.stdout + launch.stderr)
        command = """
            source "$1"
            watchdog() { :; }
            apt-get() { :; }
            nvidia-smi() { :; }
            python3() {
                mkdir -p "$3/bin"
                ln -s /bin/true "$3/bin/python"
            }
            run_training() { test -s "$1/requirements.txt" && test -s "$1/train.py"; }
            shutdown() { :; }
            bootstrap "$2"
        """
        work = self.work / "archive-bootstrap"
        result = self.shell("-c", command, "test", self.cloud / "user-data", work)
        self.assertEqual(result.returncode, 0, result.stderr + (work / "training.log").read_text())
        for file in ("requirements.txt", "train_tokenizer.py", "prepare_data.py", "train.py", "sample.py"):
            self.assertEqual((work / "repo" / file).read_bytes(), (ROOT / file).read_bytes())

    def test_bootstrap_cpu_and_s3_resume(self):
        (self.work / "turkish.txt").write_text(
            "".join(f"{i}. İstanbul, Iğdır, İzmir ve ışık. Çağdaş Türkçe!\n" for i in range(160)),
            encoding="utf-8",
        )
        command = (
            'source "$1"; run_training "$2" "$3/artifacts" "$4" > "$3/training.log" 2>&1; '
            'sync_live "$3/training.log" "$3/artifacts" "$3"'
        )
        artifacts = self.cloud / BUCKET / "runs/test"
        for stage in ("initial", "replacement"):
            local = self.work / stage
            local.mkdir()
            proc = self.shell("-c", command, "test", AWS / "bootstrap.sh", ROOT, local,
                              self.bin / "tiny-python")
            self.assertEqual(proc.returncode, 0, proc.stderr + (local / "training.log").read_text())
            self.assertTrue((artifacts / "model.pt").is_file())
            self.assertTrue((artifacts / "ckpt.pt").is_file())
            self.assertTrue((artifacts / "sample.txt").read_text().startswith("İstanbul"))
        log = (artifacts / "training.log").read_text()
        self.assertIn("Restoring prepared data from S3", log)
        self.assertIn("Resuming at step 2", log)
        self.assertNotIn("Streaming and preparing", log)

    def test_final_checkpoint_cannot_be_overwritten_by_periodic_upload(self):
        command = """
            source "$1"
            work=$2
            push_object() {
                if [[ $2 == ckpt.pt ]]; then
                    if [[ $(<"$1") == older ]]; then
                        touch "$work/started"
                        for i in {1..100}; do
                            if [[ -f $work/release ]]; then break; fi
                            sleep .01
                        done
                    fi
                    cp "$1" "$work/published"
                fi
            }
            mkdir "$work/artifacts"
            echo older > "$work/artifacts/ckpt.pt"
            touch "$work/training.log"
            sync_live "$work/training.log" "$work/artifacts" "$work" &
            periodic=$!
            for i in {1..100}; do
                if [[ -f $work/started ]]; then break; fi
                sleep .01
            done
            test -f "$work/started"
            echo newer > "$work/ckpt.tmp"
            mv "$work/ckpt.tmp" "$work/artifacts/ckpt.pt"
            with_sync_lock "$work" upload_checkpoint "$work/artifacts" "$work" &
            final=$!
            sleep .1
            test ! -f "$work/published"
            touch "$work/release"
            wait "$periodic" "$final"
            cat "$work/published"
        """
        result = self.shell("-c", command, "test", AWS / "bootstrap.sh", self.work)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "newer")

    def test_periodic_checkpoint_upload_survives_replacement_and_resumes_after_crash(self):
        (self.work / "turkish.txt").write_text(
            "".join(f"{i}. İstanbul, Iğdır, İzmir ve ışık. Çağdaş Türkçe!\n" for i in range(160)),
            encoding="utf-8",
        )
        command = """
            source "$1"
            ln() { echo 'fixture: checkpoint hard link lost the rename race' >&2; return 1; }
            wait_for_file() {
                for i in {1..400}; do
                    if [[ -f $1 ]]; then return 0; fi
                    sleep .05
                done
                return 1
            }
            aws() {
                if [[ $1 == s3 && $2 == cp && ${4:-} == s3://*/ckpt.pt ]]; then
                    touch "$STUB_CHECKPOINT_GATE"
                    wait_for_file "$STUB_CHECKPOINT_GATE.done" || return 1
                fi
                command aws "$@"
            }
            run_training "$2" "$3/artifacts" "$4" > "$3/training.log" 2>&1 &
            trainer=$!
            wait_for_file "$3/artifacts/ckpt.pt"
            sync_live "$3/training.log" "$3/artifacts" "$3"
            code=0
            wait "$trainer" || code=$?
            test "$code" -eq 42
        """
        initial = self.work / "initial"
        initial.mkdir()
        gate = str(self.work / "advance")
        result = self.shell("-c", command, "test", AWS / "bootstrap.sh", ROOT, initial,
                            self.bin / "tiny-python", STUB_CHECKPOINT_GATE=gate)
        log = initial / "training.log"
        self.assertEqual(result.returncode, 0, result.stderr + (log.read_text() if log.exists() else ""))
        artifacts = self.cloud / BUCKET / "runs/test"
        self.assertTrue((artifacts / "ckpt.pt").is_file())
        self.assertFalse((artifacts / "model.pt").exists())

        replacement = self.work / "replacement"
        result = self.shell("-c", 'source "$1"; run_training "$2" "$3/artifacts" "$4"',
                            "test", AWS / "bootstrap.sh", ROOT, replacement,
                            self.bin / "tiny-python", STUB_CHECKPOINT_GATE=gate)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Restoring prepared data from S3", result.stdout)
        self.assertIn("Resuming at step 1", result.stdout)
        self.assertIn("Saved checkpoint at step 3", result.stdout)
        self.assertTrue((artifacts / "model.pt").is_file())

    def test_launcher_arms_off_instance_watchdog_or_terminates(self):
        key = self.work / "test-key"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
        launch = (AWS / "launch.sh", "test", "--launch")
        options = {"SSH_PUBLIC_KEY": f"{key}.pub"}
        too_costly = self.shell(*launch, "--max-usd", "100.01", **options)
        self.assertNotEqual(too_costly.returncode, 0)
        self.assertIn("at most $100", too_costly.stderr)
        self.assertFalse((self.cloud / "calls.jsonl").exists())

        success = self.shell(*launch, "--max-usd", "100", **options, BUDGET_ALERT_EMAIL="owner@example.test")
        self.assertEqual(success.returncode, 0, success.stdout + success.stderr)
        self.assertIn("Public IP: 192.0.2.228", success.stdout)
        self.assertTrue((self.cloud / BUCKET / f"runs/test/sources/{COMMIT}.tar.gz").is_file())
        user_data = (self.cloud / "user-data").read_text()
        self.assertIn("SOURCE_MODE=archive", user_data)
        self.assertNotIn(self.env["AWS_SECRET_ACCESS_KEY"], user_data)
        ops = self.calls()
        run = next(call for call in ops if call[:2] == ["ec2", "run-instances"])
        self.assertEqual(run[run.index("--count") + 1], "1")
        self.assertEqual(run[run.index("--instance-type") + 1], "g5.xlarge")
        schedule = next(call for call in ops if call[:2] == ["scheduler", "create-schedule"])
        target = json.loads(schedule[schedule.index("--target") + 1])
        self.assertEqual(json.loads(target["Input"]), {"InstanceIds": ["i-123"]})
        self.assertTrue(target["Arn"].endswith(":ec2:terminateInstances"))
        self.assertFalse(any(call[:2] == ["ec2", "terminate-instances"] for call in ops))
        cutoff_path = self.cloud / BUCKET / "runs/test/cutoff.json"
        cutoff = json.loads(cutoff_path.read_text())
        self.assertEqual(cutoff["cap"], "100.00")
        self.assertEqual(cutoff["hourly"], "1.034810")
        self.assertGreater(cutoff["seconds"] / 3600, 89)
        self.assertLess(cutoff["seconds"] / 3600, 90)
        budget = next(call for call in ops if call[:2] == ["budgets", "create-budget"])
        spec = json.loads(budget[budget.index("--budget") + 1])
        self.assertEqual(spec["CostFilters"]["TagKeyValue"], ["user:project$turkish-llm-125m"])
        notification = json.loads(budget[budget.index("--notifications-with-subscribers") + 1])[0]
        self.assertEqual(notification["Notification"]["Threshold"], 100)
        self.assertEqual(notification["Subscribers"][0]["Address"], "owner@example.test")

        fallback = self.shell(*launch, **options, LAUNCH_ATTEMPT="2", STUB_NO_PRICING="1", STUB_NO_BUDGETS="1")
        self.assertEqual(fallback.returncode, 0, fallback.stderr)
        self.assertIn("documented us-east-1 on-demand price fallback", fallback.stderr)
        self.assertIn("Could not create the advisory AWS Budget", fallback.stderr)
        self.assertEqual(json.loads(cutoff_path.read_text()), cutoff)

        failed = self.shell(*launch, **options, STUB_NO_SCHEDULER="1")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Watchdog is not confirmed; terminating i-123 immediately", failed.stderr)
        self.assertEqual(self.calls()[-1], ["ec2", "terminate-instances", "--instance-ids", "i-123"])

        before = len(self.calls())
        no_id = self.shell(*launch, **options, STUB_NO_INSTANCE_ID="1",
                           STUB_SUBNET_ERRORS='{"subnet-a":"InsufficientInstanceCapacity"}')
        self.assertNotEqual(no_id.returncode, 0)
        self.assertIn("Unexpected launch response: None", no_id.stderr)
        self.assertIn("Watchdog is not confirmed; terminating i-123 immediately", no_id.stderr)
        calls = self.calls()[before:]
        runs = [call for call in calls if call[:2] == ["ec2", "run-instances"]]
        self.assertEqual(len(runs), 2)
        lookup, terminate = calls[-2:]
        token = runs[-1][runs[-1].index("--client-token") + 1]
        self.assertIn(f"Name=client-token,Values={token}", lookup)
        self.assertIn("Name=tag:run,Values=test", lookup)
        self.assertEqual(terminate, ["ec2", "terminate-instances", "--instance-ids", "i-123"])

    def test_launcher_falls_back_across_subnets_and_reuses_run_resources(self):
        key = self.work / "test-key"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
        launch = (AWS / "launch.sh", "test", "--launch", "--max-usd", "100")
        options = {"SSH_PUBLIC_KEY": f"{key}.pub"}
        errors = {"subnet-a": "InsufficientInstanceCapacity", "subnet-b": "Unsupported",
                  "subnet-c": "InsufficientInstanceCapacity"}
        failed = self.shell(*launch, **options, STUB_SUBNET_ERRORS=json.dumps(errors))
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("EC2 rejected all offered g5.xlarge subnets", failed.stderr)
        self.assertNotIn("URGENT", failed.stderr)
        first_calls = self.calls()
        cutoff_path = self.cloud / BUCKET / "runs/test/cutoff.json"
        cutoff = cutoff_path.read_bytes()

        del errors["subnet-c"]
        rerun = self.shell(*launch, **options, STUB_SUBNET_ERRORS=json.dumps(errors), STUB_REUSE_RESOURCES="1")
        self.assertEqual(rerun.returncode, 0, rerun.stdout + rerun.stderr)
        self.assertIn("Instance ID: i-123", rerun.stdout)
        self.assertEqual(cutoff_path.read_bytes(), cutoff)
        calls = self.calls()
        attempts = [call for call in calls if call[:2] == ["ec2", "run-instances"]]
        subnets = [json.loads(call[call.index("--network-interfaces") + 1])[0]["SubnetId"] for call in attempts]
        tokens = [call[call.index("--client-token") + 1] for call in attempts]
        self.assertEqual(subnets, ["subnet-a", "subnet-b", "subnet-c"] * 2)
        self.assertEqual(len(set(tokens[:3])), 3)
        self.assertEqual(tokens[:3], tokens[3:])
        self.assertTrue(all(len(token) <= 64 for token in tokens))
        schedule = ["scheduler", "create-schedule"]
        self.assertFalse(any(call[:2] == schedule for call in first_calls))
        self.assertEqual(sum(call[:2] == schedule for call in calls), 1)
        self.assertFalse(any(call[:2] == ["ec2", "terminate-instances"] for call in calls))
        creates = {("s3api", "create-bucket"), ("iam", "create-role"), ("iam", "create-instance-profile"),
                   ("iam", "add-role-to-instance-profile"), ("ec2", "create-security-group"),
                   ("ec2", "authorize-security-group-ingress"), ("ec2", "import-key-pair"),
                   ("scheduler", "create-schedule-group"), ("s3api", "put-object")}
        self.assertEqual({tuple(call[:2]) for call in first_calls} & creates, creates)
        self.assertFalse(any(tuple(call[:2]) in creates for call in calls[len(first_calls):]))

    def test_status_and_teardown_keep_artifacts(self):
        log = self.cloud / BUCKET / "runs/test/training.log"
        log.parent.mkdir(parents=True)
        throughput = "step 20/200 | loss 9.4586 | 19,286 tokens/s | ETA 0.04 h (training only)"
        log.write_text(throughput + "\n" + "later line\n" * 25)
        status = self.shell(AWS / "status.sh", "test", STUB_ACTIVE="1")
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertIn("i-123\trunning", status.stdout)
        self.assertIn("Latest throughput and ETA:\n" + throughput, status.stdout)
        teardown = self.shell(AWS / "teardown.sh", "test", STUB_ACTIVE="1")
        self.assertEqual(teardown.returncode, 0, teardown.stderr)
        self.assertIn("Terminated: i-123", teardown.stdout)
        self.assertTrue(log.is_file())


if __name__ == "__main__":
    unittest.main()
