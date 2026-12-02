#!/usr/bin/env bash
set -euo pipefail

repo_url=https://github.com/emre9690/turkish-llm-125m.git
dataset_revision=af9c13333eb981300149d5ca60a8e9d659b276b9

remote() { printf 's3://%s/%s/%s' "$BUCKET" "$RUN_PREFIX" "$1"; }
push_object() { aws s3 cp "$1" "$(remote "$2")" --only-show-errors; }
pull_object() { aws s3 cp "$(remote "$1")" "$2" --only-show-errors; }
remote_has() {
    local key="$RUN_PREFIX/$1" objects
    objects=$(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$key" \
        --query 'Contents[].Key' --output text) || return 2
    tr '\t' '\n' <<< "$objects" | grep -Fxq "$key"
}

maybe_pull() {
    local rc=0
    remote_has "$1" || rc=$?
    case "$rc" in
        0) pull_object "$1" "$2" ;;
        1) return 0 ;;
        *) return "$rc" ;;
    esac
}

with_sync_lock() (
    local state_dir=$1
    shift
    exec 9>"$state_dir/sync.lock" || return 1
    flock 9 || return 1
    "$@"
)

upload_checkpoint() {
    local artifacts=$1 state_dir=$2 signature previous rc=0
    [[ -f $artifacts/ckpt.pt ]] || return 0
    rm -f "$state_dir/ckpt.snapshot"
    ln "$artifacts/ckpt.pt" "$state_dir/ckpt.snapshot" || return 1
    signature=$(stat -c '%i:%s:%y' "$state_dir/ckpt.snapshot") || return 1
    previous=$(cat "$state_dir/checkpoint.last" 2>/dev/null || true)
    if [[ $signature != "$previous" ]]; then
        if push_object "$state_dir/ckpt.snapshot" ckpt.pt; then
            printf '%s\n' "$signature" > "$state_dir/checkpoint.last"
        else
            rc=1
        fi
    fi
    rm -f "$state_dir/ckpt.snapshot"
    return "$rc"
}

sync_live_locked() {
    local log=$1 artifacts=$2 state_dir=$3 rc=0
    cp "$log" "$state_dir/log.snapshot" \
        && push_object "$state_dir/log.snapshot" training.log || rc=1
    upload_checkpoint "$artifacts" "$state_dir" || rc=1
    return "$rc"
}

sync_live() { with_sync_lock "$3" sync_live_locked "$@"; }

run_training() {
    local repo=$1 artifacts=$2 py=$3
    local plan="$artifacts/run.plan" recorded="$artifacts/run.recorded"
    local tokenizer="$artifacts/tokenizer.json" data="$artifacts/data" checkpoint="$artifacts/ckpt.pt"
    mkdir -p "$artifacts"
    printf 'commit=%s\ndataset=%s\ntrain_tokens=2500000000\nvalidation_tokens=1000000\nprecision=bf16\nbatch=8\naccumulation=8\n' \
        "$REPO_COMMIT" "$dataset_revision" > "$plan"
    maybe_pull run.plan "$recorded"
    if [[ -f $recorded ]]; then
        cmp "$plan" "$recorded" || { echo "S3 run plan differs; use the original commit and configuration"; return 1; }
    else
        push_object "$plan" run.plan
    fi

    maybe_pull tokenizer.json "$tokenizer"
    if [[ ! -f $tokenizer ]]; then
        echo "Training the Turkish tokenizer"
        "$py" "$repo/train_tokenizer.py" --dataset-revision "$dataset_revision" --output "$tokenizer"
        push_object "$tokenizer" tokenizer.json
    fi
    maybe_pull ckpt.pt "$checkpoint"
    mkdir -p "$artifacts/metadata"
    maybe_pull data/manifest.json "$artifacts/metadata/manifest.json"
    if [[ -f $artifacts/metadata/manifest.json ]]; then
        echo "Restoring prepared data from S3"
        mkdir -p "$data"
        aws s3 sync "$(remote data)/" "$data/" --only-show-errors
        cmp "$data/manifest.json" "$artifacts/metadata/manifest.json"
    else
        if [[ -f $checkpoint ]]; then
            echo "Checkpoint exists but the S3 dataset manifest is missing; refuse to resume"
            return 1
        fi
        echo "Streaming and preparing 2.5B training tokens"
        "$py" "$repo/prepare_data.py" --dataset-revision "$dataset_revision" --tokenizer "$tokenizer" --output "$data"
        aws s3 sync "$data/" "$(remote data)/" --exclude manifest.json --only-show-errors
        push_object "$data/manifest.json" data/manifest.json
    fi
    local resume=()
    if [[ -f $checkpoint ]]; then resume=(--resume); fi
    echo "Starting GPT training"
    "$py" -u "$repo/train.py" --device cuda --precision bf16 --batch-size 8 --grad-accum 8 \
        --data "$data" --checkpoint "$checkpoint" "${resume[@]}"
    local state_dir
    state_dir=$(dirname -- "$artifacts")
    with_sync_lock "$state_dir" upload_checkpoint "$artifacts" "$state_dir"
    "$py" - "$checkpoint" "$artifacts/model.pt" <<'PY'
import sys
import torch

state = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)
if state["step"] != state["schedule"]["steps"]:
    raise SystemExit("Training did not reach the planned final step; retaining the resumable checkpoint")
torch.save({key: state[key] for key in ("config", "model", "tokenizer_sha256")}, sys.argv[2])
PY
    "$py" "$repo/sample.py" "İstanbul'da bir sabah" --checkpoint "$artifacts/model.pt" --tokenizer "$tokenizer" \
        > "$artifacts/sample.txt"
    push_object "$artifacts/model.pt" model.pt
    push_object "$artifacts/sample.txt" sample.txt
    echo "Training complete; model.pt and sample.txt uploaded"
}

watchdog() {
    local deadline=$1
    [[ $(date -u -d "$deadline" +%s) -gt $(date -u +%s) ]] || return 1
    printf '[Unit]\nDescription=Terminate Turkish GPT training instance\n[Service]\nType=oneshot\nExecStart=/usr/sbin/shutdown -h now\n' \
        > /etc/systemd/system/turkish-llm-deadline.service
    printf '[Unit]\nDescription=Turkish GPT training deadline\n[Timer]\nOnCalendar=%s\nPersistent=true\nAccuracySec=1s\n[Install]\nWantedBy=timers.target\n' \
        "$deadline" > /etc/systemd/system/turkish-llm-deadline.timer
    systemctl daemon-reload
    systemctl enable --now turkish-llm-deadline.timer
}

bootstrap() (
    : "${BUCKET:?Missing launch bucket}" "${RUN_PREFIX:?Missing launch prefix}" \
      "${REPO_COMMIT:?Missing source commit}" "${DEADLINE_UTC:?Missing launch deadline}"
    [[ ${SOURCE_MODE:-} == public || ${SOURCE_MODE:-} == archive ]] \
        || { echo "Run through aws/launch.sh" >&2; return 1; }
    work=${1:-/opt/turkish-llm-125m}
    worker=
    sync_ready=0
    log="$work/training.log"
    # shellcheck disable=SC2317
    finish() {
        local code=$?
        trap - EXIT
        if [[ -n $worker ]]; then kill "$worker" 2>/dev/null || true; fi
        printf 'Bootstrap exit: %s (%s)\n' "$code" "$(date -u +%FT%TZ)"
        if (( sync_ready )); then
            timeout 90 bash -c 'sync_live "$@"' bash "$log" "$work/artifacts" "$work" \
                || printf 'Final log/checkpoint sync failed\n' >&2
        fi
        shutdown -h now
        exit "$code"
    }
    trap finish EXIT
    watchdog "$DEADLINE_UTC"
    mkdir -p "$work"
    exec >>"$log" 2>&1
    echo "Bootstrap started; absolute deadline: $DEADLINE_UTC"
    export AWS_PAGER="" DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4
    apt-get update -qq
    apt-get install -y -qq git python3-venv awscli
    export -f remote push_object with_sync_lock upload_checkpoint sync_live_locked sync_live
    sync_ready=1
    (
        while true; do
            sync_live "$log" "$work/artifacts" "$work" || echo "Periodic artifact upload failed; will retry"
            sleep 60
        done
    ) &
    worker=$!

    nvidia-smi
    if [[ $SOURCE_MODE == public ]]; then
        git clone --branch main --single-branch "$repo_url" "$work/repo"
        git -C "$work/repo" checkout --detach "$REPO_COMMIT"
    else
        mkdir -p "$work/repo"
        pull_object "sources/$REPO_COMMIT.tar.gz" "$work/source.tar.gz"
        tar -xzf "$work/source.tar.gz" -C "$work/repo"
    fi
    python3 -m venv "$work/.venv"
    local py="$work/.venv/bin/python"
    "$py" -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
    "$py" -m pip install -r "$work/repo/requirements.txt"
    "$py" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "Expected a working BF16 GPU"'
    run_training "$work/repo" "$work/artifacts" "$py"
)

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then bootstrap; fi
