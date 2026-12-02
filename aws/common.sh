#!/usr/bin/env bash

project=turkish-llm-125m
region=${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}

die() { printf '%s\n' "$*" >&2; exit 1; }
cloud() { aws --region "$region" "$@"; }

init() {
    run=${1:-}
    [[ $run =~ ^[a-z0-9][a-z0-9-]{0,31}$ ]] || die "Use a run ID of 1–32 lowercase letters, digits or hyphens, starting with a letter or digit."
    [[ $region =~ ^[a-z]{2}(-[a-z]+)+-[0-9]+$ ]] || die "Invalid AWS region"
    export AWS_PAGER=""
    identity=$(cloud sts get-caller-identity --output json)
    account=$(jq -er '.Account | select(test("^[0-9]{12}$"))' <<< "$identity")
    partition=$(jq -er '.Arn | split(":")[1]' <<< "$identity")
    bucket="$project-$account-$region"
    # shellcheck disable=SC2034
    name="$project-$region-$run"
    timer_name="tllm-watchdog-$region-$run"
    # shellcheck disable=SC2034
    prefix="runs/$run"
}

instances() {
    cloud ec2 describe-instances --filters \
        "Name=tag:project,Values=$project" "Name=tag:run,Values=$run" "$@" \
        --query 'Reservations[].Instances[]' --output json
}

owned_bucket() {
    local tags
    tags=$(cloud s3api get-bucket-tagging --bucket "$bucket" --expected-bucket-owner "$account" --output json)
    jq -e --arg project "$project" 'any(.TagSet[]; .Key == "project" and .Value == $project)' \
        <<< "$tags" >/dev/null || die "Refusing to use untagged bucket $bucket"
}

tagged_iam() {
    jq -e --arg project "$project" --arg run "$run" \
        'any(.Tags[]?; .Key == "project" and .Value == $project) and any(.Tags[]?; .Key == "run" and .Value == $run)' \
        >/dev/null
}

ensure_watchdog() {
    local group group_tags role policy trust
    group_arn="arn:$partition:scheduler:$region:$account:schedule-group/$timer_name"
    if group=$(cloud scheduler get-schedule-group --name "$timer_name" 2>&1); then
        group_tags=$(cloud scheduler list-tags-for-resource --resource-arn "$group_arn" --output json)
        tagged_iam <<< "$group_tags" || die "Refusing to reuse an unrelated Scheduler group"
    else
        [[ $group == *ResourceNotFoundException* ]] || die "$group"
        cloud scheduler create-schedule-group --name "$timer_name" \
            --tags "Key=project,Value=$project" "Key=run,Value=$run" >/dev/null
    fi
    trust=$(jq -cn --arg account "$account" --arg group "$group_arn" '{
        Version:"2012-10-17",Statement:[{Effect:"Allow",Principal:{Service:"scheduler.amazonaws.com"},
            Action:"sts:AssumeRole",Condition:{StringEquals:{"aws:SourceAccount":$account},
            ArnEquals:{"aws:SourceArn":$group}}}]}')
    if role=$(cloud iam get-role --role-name "$timer_name" --query Role --output json 2>&1); then
        tagged_iam <<< "$role" || die "Refusing to reuse an unrelated Scheduler role"
        jq -e --argjson trust "$trust" '.AssumeRolePolicyDocument == $trust' <<< "$role" >/dev/null \
            || die "Existing Scheduler role has unexpected trust"
    else
        [[ $role == *NoSuchEntity* ]] || die "$role"
        role=$(cloud iam create-role --role-name "$timer_name" --assume-role-policy-document "$trust" \
            --tags "Key=project,Value=$project" "Key=run,Value=$run" --query Role --output json)
    fi
    policy=$(jq -cn --arg instance "arn:$partition:ec2:$region:$account:instance/*" \
        --arg project "$project" --arg run "$run" '{
        Version:"2012-10-17",Statement:[{Effect:"Allow",Action:"ec2:TerminateInstances",Resource:$instance,
            Condition:{StringEquals:{"ec2:ResourceTag/project":$project,"ec2:ResourceTag/run":$run}}}]}')
    cloud iam put-role-policy --role-name "$timer_name" --policy-name terminate-training-instance --policy-document "$policy"
    # shellcheck disable=SC2034
    watchdog_role=$(jq -er '.Arn' <<< "$role")
}
