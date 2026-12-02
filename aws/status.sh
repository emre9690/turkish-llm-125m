#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=aws/common.sh
source "$script_dir/common.sh"

[[ $# == 1 ]] || die "Usage: bash aws/status.sh RUN_ID"
init "$1"
# shellcheck disable=SC2119
instances | jq -r '
    if length == 0 then "No EC2 instances found"
    else sort_by(.LaunchTime) | reverse | .[] |
        [.InstanceId, .State.Name, (.PublicIpAddress // "-"), .LaunchTime] | @tsv end'
owned_bucket
log_key="$prefix/training.log"
log=$(cloud s3api list-objects-v2 --bucket "$bucket" --prefix "$log_key" --query 'Contents[].Key' --output json)
if ! jq -e --arg key "$log_key" 'any(.[]?; . == $key)' <<< "$log" >/dev/null; then
    printf 'No log uploaded yet: s3://%s/%s\n' "$bucket" "$log_key"
    exit 0
fi
snapshot=$(mktemp)
trap 'rm -f "$snapshot"' EXIT
cloud s3 cp "s3://$bucket/$log_key" "$snapshot" --only-show-errors
printf '\nLast 20 log lines:\n'
tail -n 20 "$snapshot"
printf '\nLatest throughput and ETA:\n'
awk '/tokens\/s .*ETA/ { last=$0 } END { print last ? last : "No training throughput logged yet" }' "$snapshot"
