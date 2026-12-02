#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=aws/common.sh
source "$script_dir/common.sh"

[[ $# == 1 || ( $# == 2 && $2 == --delete-bucket ) ]] || die "Usage: bash aws/teardown.sh RUN_ID [--delete-bucket]"
init "$1"
current=$(instances 'Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down')
mapfile -t ids < <(jq -r '.[].InstanceId' <<< "$current")
if (( ${#ids[@]} )); then
    cloud ec2 terminate-instances --instance-ids "${ids[@]}" >/dev/null
    cloud ec2 wait instance-terminated --instance-ids "${ids[@]}"
    printf 'Terminated: %s\n' "${ids[*]}"
fi

groups=$(cloud ec2 describe-security-groups --filters "Name=group-name,Values=$name" \
    "Name=tag:project,Values=$project" "Name=tag:run,Values=$run" --query 'SecurityGroups[].GroupId' --output json)
mapfile -t ids < <(jq -r '.[]?' <<< "$groups")
for id in "${ids[@]}"; do
    cloud ec2 delete-security-group --group-id "$id"
done
keys=$(cloud ec2 describe-key-pairs --filters "Name=key-name,Values=$name" \
    "Name=tag:project,Values=$project" "Name=tag:run,Values=$run" --query 'KeyPairs[].KeyPairId' --output json)
mapfile -t ids < <(jq -r '.[]?' <<< "$keys")
for id in "${ids[@]}"; do
    cloud ec2 delete-key-pair --key-pair-id "$id"
done
if profile=$(cloud iam get-instance-profile --instance-profile-name "$name" --query InstanceProfile --output json 2>&1); then
    tagged_iam <<< "$profile" || die "Refusing to delete an unrelated IAM instance profile"
    jq -e --arg name "$name" 'all(.Roles[]; .RoleName == $name)' <<< "$profile" >/dev/null \
        || die "Instance profile has an unrelated role"
    if [[ $(jq '.Roles | length' <<< "$profile") != 0 ]]; then
        cloud iam remove-role-from-instance-profile --instance-profile-name "$name" --role-name "$name"
    fi
    cloud iam delete-instance-profile --instance-profile-name "$name"
else
    [[ $profile == *NoSuchEntity* ]] || die "$profile"
fi
if role=$(cloud iam get-role --role-name "$name" --query Role --output json 2>&1); then
    tagged_iam <<< "$role" || die "Refusing to delete an unrelated IAM role"
    policies=$(cloud iam list-role-policies --role-name "$name" --query PolicyNames --output json)
    if jq -e 'any(.[]; . == "training-artifacts")' <<< "$policies" >/dev/null; then
        cloud iam delete-role-policy --role-name "$name" --policy-name training-artifacts
    fi
    cloud iam delete-role --role-name "$name"
else
    [[ $role == *NoSuchEntity* ]] || die "$role"
fi
if group=$(cloud scheduler get-schedule-group --name "$timer_name" --output json 2>&1); then
    group_arn=$(jq -er '.Arn' <<< "$group")
    group_tags=$(cloud scheduler list-tags-for-resource --resource-arn "$group_arn" --output json)
    tagged_iam <<< "$group_tags" || die "Refusing to delete an unrelated Scheduler group"
    cloud scheduler delete-schedule-group --name "$timer_name"
else
    [[ $group == *ResourceNotFoundException* ]] || die "$group"
fi
if role=$(cloud iam get-role --role-name "$timer_name" --query Role --output json 2>&1); then
    tagged_iam <<< "$role" || die "Refusing to delete an unrelated Scheduler role"
    policies=$(cloud iam list-role-policies --role-name "$timer_name" --query PolicyNames --output json)
    if jq -e 'any(.[]; . == "terminate-training-instance")' <<< "$policies" >/dev/null; then
        cloud iam delete-role-policy --role-name "$timer_name" --policy-name terminate-training-instance
    fi
    cloud iam delete-role --role-name "$timer_name"
else
    [[ $role == *NoSuchEntity* ]] || die "$role"
fi

if [[ ${2:-} != --delete-bucket ]]; then
    printf 'Kept s3://%s/%s/\n' "$bucket" "$prefix"
    exit 0
fi
owned_bucket
versioning=$(cloud s3api get-bucket-versioning --bucket "$bucket" --query Status --output text)
[[ $versioning == None ]] || die "Bucket versioning has been configured; refusing automatic deletion"
others=$(cloud ec2 describe-instances --filters "Name=tag:project,Values=$project" \
    'Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down' \
    --query 'Reservations[].Instances[].InstanceId' --output json)
[[ $(jq length <<< "$others") == 0 ]] || die "Other project instances are still active; retained bucket"
objects=$(cloud s3api list-objects-v2 --bucket "$bucket" --query 'Contents[].Key' --output json)
jq -e --arg prefix "$prefix/" 'all(.[]?; startswith($prefix))' <<< "$objects" >/dev/null \
    || die "Bucket contains objects outside this run; retained bucket"
cloud s3 rm "s3://$bucket/$prefix/" --recursive --only-show-errors
cloud s3api delete-bucket --bucket "$bucket" --expected-bucket-owner "$account"
