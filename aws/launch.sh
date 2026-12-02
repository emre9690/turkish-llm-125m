#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=aws/common.sh
source "$script_dir/common.sh"
# shellcheck source=aws/budget.sh
source "$script_dir/budget.sh"

if [[ ${2:-} != --launch || ( $# != 2 && ( $# != 4 || $3 != --max-usd ) ) ]]; then
    die "Usage: bash aws/launch.sh RUN_ID --launch [--max-usd DOLLARS]"
fi
[[ $(aws --version 2>&1) == aws-cli/2.* ]] || die "Install a current AWS CLI v2 (EventBridge Scheduler support is required)"
: "${AWS_ACCESS_KEY_ID:?Export AWS_ACCESS_KEY_ID}"
: "${AWS_SECRET_ACCESS_KEY:?Export AWS_SECRET_ACCESS_KEY}"
: "${SSH_PUBLIC_KEY:?Set SSH_PUBLIC_KEY to the path of your existing SSH public key}"
[[ -r $SSH_PUBLIC_KEY ]] || die "Cannot read the SSH public key"
attempt=${LAUNCH_ATTEMPT:-1}
[[ $attempt =~ ^[1-9][0-9]{0,3}$ ]] || die "LAUNCH_ATTEMPT must be an integer from 1 to 9999"
budget=$(validate_cap "${4:-100}")
ssh_ip=$(curl -fsS --max-time 15 https://checkip.amazonaws.com)
cidr=$(python3 -c 'import ipaddress, sys; print(f"{ipaddress.IPv4Address(sys.argv[1].strip())}/32")' "$ssh_ip")
commit=$(git -C "$script_dir" rev-parse HEAD)
[[ $(git -C "$script_dir" rev-parse --is-shallow-repository) == false ]] \
    || die "Use a full (non-shallow) checkout of the repository"
git -C "$script_dir" fetch origin main
git -C "$script_dir" merge-base --is-ancestor "$commit" FETCH_HEAD \
    || die "Launch from a commit merged into main"
git -C "$script_dir" diff --quiet HEAD -- . || die "Commit local launcher edits before launching"
source_mode=archive
if curl -fsSI --max-time 15 "https://codeload.github.com/emre9690/turkish-llm-125m/tar.gz/$commit" >/dev/null 2>&1; then
    source_mode=public
fi
fingerprint=$(ssh-keygen -lf "$SSH_PUBLIC_KEY" | awk 'NR == 1 { print $2 }')
[[ $fingerprint == SHA256:* ]] || die "Expected an OpenSSH public key"
init "$1"

active=$(instances 'Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down')
[[ $(jq length <<< "$active") == 0 ]] || die "Run $run already has an active instance"
quote=$(runtime_quote "$budget")

parameter=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id
ami=$(cloud ssm get-parameter --name "$parameter" --query Parameter.Value --output text)
[[ $ami =~ ^ami-[0-9a-f]+$ ]] || die "SSM did not return a usable AMI"
root=$(cloud ec2 describe-images --image-ids "$ami" --query 'Images[0].RootDeviceName' --output text)
[[ $root == /dev/* ]] || die "Could not identify the AMI root device"
vpc=$(cloud ec2 describe-vpcs --filters Name=is-default,Values=true \
    --query 'Vpcs[0].VpcId' --output text)
[[ $vpc == vpc-* ]] || die "This launcher needs a default VPC with a public default subnet"
available=$(cloud ec2 describe-instance-type-offerings --location-type availability-zone \
    --filters Name=instance-type,Values=g5.xlarge --query 'InstanceTypeOfferings[].Location' --output json)
subnets=$(cloud ec2 describe-subnets --filters "Name=vpc-id,Values=$vpc" Name=default-for-az,Values=true \
    Name=state,Values=available Name=map-public-ip-on-launch,Values=true --query Subnets --output json)
candidates=$(jq -r --argjson offered "$available" 'sort_by(.AvailabilityZone)[] |
    select(.AvailabilityZone as $az | $offered | index($az)) | [.SubnetId, .AvailabilityZone] | @tsv' <<< "$subnets")
[[ -n $candidates ]] || die "No public default subnet in a g5.xlarge availability zone"

if head=$(cloud s3api head-bucket --bucket "$bucket" --expected-bucket-owner "$account" 2>&1); then
    owned_bucket
else
    [[ $head == *"(404)"* || $head == *NoSuchBucket* ]] || die "$head"
    location=()
    if [[ $region != us-east-1 ]]; then location=(--create-bucket-configuration "LocationConstraint=$region"); fi
    cloud s3api create-bucket --bucket "$bucket" "${location[@]}" >/dev/null
    cloud s3api put-bucket-tagging --bucket "$bucket" --expected-bucket-owner "$account" \
        --tagging "TagSet=[{Key=project,Value=$project}]"
fi
cloud s3api put-public-access-block --bucket "$bucket" --expected-bucket-owner "$account" \
    --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
if [[ $source_mode == archive ]]; then
    printf 'GitHub commit is not anonymously reachable; staging only committed source in the private run prefix.\n'
    repo_root=$(git -C "$script_dir" rev-parse --show-toplevel)
    git -C "$repo_root" archive --format=tar.gz "$commit" \
        | cloud s3 cp - "s3://$bucket/$prefix/sources/$commit.tar.gz" --only-show-errors
fi
policy=$(jq -cn --arg bucket "arn:$partition:s3:::$bucket" --arg prefix "$prefix" '{
    Version:"2012-10-17",Statement:[
        {Effect:"Allow",Action:["s3:ListBucket"],Resource:$bucket,
         Condition:{StringLike:{"s3:prefix":[$prefix,($prefix+"/*")]}}},
        {Effect:"Allow",Action:["s3:GetObject","s3:PutObject","s3:AbortMultipartUpload"],Resource:($bucket+"/"+$prefix+"/*")},
        {Effect:"Deny",Action:"s3:PutObject",Resource:($bucket+"/"+$prefix+"/cutoff.json")}
    ]}')
trust='{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
if role_info=$(cloud iam get-role --role-name "$name" --query Role --output json 2>&1); then
    tagged_iam <<< "$role_info" || die "Refusing to reuse an unrelated IAM role"
    jq -e --argjson trust "$trust" '.AssumeRolePolicyDocument == $trust' <<< "$role_info" >/dev/null \
        || die "Existing IAM role has a different trust policy"
    managed=$(cloud iam list-attached-role-policies --role-name "$name" --query AttachedPolicies --output json)
    inline=$(cloud iam list-role-policies --role-name "$name" --query PolicyNames --output json)
    if [[ $(jq length <<< "$managed") != 0 ]] || ! jq -e 'all(.[]; . == "training-artifacts")' <<< "$inline" >/dev/null; then
        die "Existing IAM role has unexpected policies"
    fi
else
    [[ $role_info == *NoSuchEntity* ]] || die "$role_info"
    cloud iam create-role --role-name "$name" --assume-role-policy-document "$trust" \
        --tags "Key=project,Value=$project" "Key=run,Value=$run" >/dev/null
fi
cloud iam put-role-policy --role-name "$name" --policy-name training-artifacts --policy-document "$policy"
if profile_info=$(cloud iam get-instance-profile --instance-profile-name "$name" --query InstanceProfile --output json 2>&1); then
    tagged_iam <<< "$profile_info" || die "Refusing to reuse an unrelated IAM instance profile"
    jq -e --arg name "$name" 'all(.Roles[]; .RoleName == $name)' <<< "$profile_info" >/dev/null \
        || die "Existing IAM profile has a different role"
else
    [[ $profile_info == *NoSuchEntity* ]] || die "$profile_info"
    profile_info=$(cloud iam create-instance-profile --instance-profile-name "$name" \
        --tags "Key=project,Value=$project" "Key=run,Value=$run" --query InstanceProfile --output json)
fi
if [[ $(jq '.Roles | length' <<< "$profile_info") == 0 ]]; then
    cloud iam add-role-to-instance-profile --instance-profile-name "$name" --role-name "$name"
fi
cloud iam wait instance-profile-exists --instance-profile-name "$name"

tags="Tags=[{Key=project,Value=$project},{Key=run,Value=$run}]"
groups=$(cloud ec2 describe-security-groups --filters "Name=vpc-id,Values=$vpc" "Name=group-name,Values=$name" \
    --query SecurityGroups --output json)
if [[ $(jq length <<< "$groups") == 0 ]]; then
    sg=$(cloud ec2 create-security-group --group-name "$name" --description "SSH for $project/$run" \
        --vpc-id "$vpc" --tag-specifications "ResourceType=security-group,$tags" --query GroupId --output text)
    cloud ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$cidr" >/dev/null
else
    jq '.[0]' <<< "$groups" | tagged_iam || die "Refusing to reuse an unrelated security group"
    sg=$(jq -er '.[0].GroupId' <<< "$groups")
    rules=$(jq '.[0].IpPermissions' <<< "$groups")
    if [[ $(jq length <<< "$rules") == 0 ]]; then
        cloud ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$cidr" >/dev/null
    else
        jq -e --arg cidr "$cidr" 'length == 1 and (.[0] |
            .IpProtocol == "tcp" and .FromPort == 22 and .ToPort == 22 and
            [.IpRanges[].CidrIp] == [$cidr] and
            (.Ipv6Ranges + .PrefixListIds + .UserIdGroupPairs | length) == 0)' \
            <<< "$rules" >/dev/null || die "Existing security group does not allow only SSH from $cidr"
    fi
fi
keys=$(cloud ec2 describe-key-pairs --filters "Name=key-name,Values=$name" --query KeyPairs --output json)
if [[ $(jq length <<< "$keys") == 0 ]]; then
    cloud ec2 import-key-pair --key-name "$name" --public-key-material "fileb://$SSH_PUBLIC_KEY" \
        --tag-specifications "ResourceType=key-pair,Tags=[{Key=project,Value=$project},{Key=run,Value=$run},{Key=ssh-sha256,Value=$fingerprint}]" >/dev/null
else
    key=$(jq '.[0]' <<< "$keys")
    tagged_iam <<< "$key" || die "Refusing to reuse an unrelated key pair"
    jq -e --arg fingerprint "$fingerprint" 'any(.Tags[]; .Key == "ssh-sha256" and .Value == $fingerprint)' \
        <<< "$key" >/dev/null || die "Existing EC2 key pair does not match the supplied public key"
fi

user_data=$(mktemp)
instance_id=
schedule_created=0
token=
launch_attempted=0
cleanup() {
    local rc=$? matches ids retry
    rm -f "$user_data" "$user_data.budget.json"
    if (( launch_attempted && ! schedule_created )); then
        ids=()
        if [[ -n $instance_id ]]; then
            ids=("$instance_id")
        else
            for retry in 1 2 3 4 5; do
                if matches=$(instances "Name=client-token,Values=$token" \
                    'Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down'); then
                    mapfile -t ids < <(jq -r '.[].InstanceId' <<< "$matches")
                    if (( ${#ids[@]} )); then break; fi
                fi
                if (( retry < 5 )); then sleep 3; fi
            done
        fi
        if (( ${#ids[@]} )); then
            printf 'Watchdog is not confirmed; terminating %s immediately\n' "${ids[*]}" >&2
            cloud ec2 terminate-instances --instance-ids "${ids[@]}" >/dev/null \
                || printf 'URGENT: terminate %s manually now\n' "${ids[*]}" >&2
        else
            printf 'URGENT: could not confirm whether EC2 launched; check region %s for client token %s\n' \
                "$region" "$token" >&2
        fi
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
ensure_watchdog
reserve_deadline "$user_data.budget.json" "$quote"
deadline=$(date -u -d "@$cutoff" '+%Y-%m-%d %H:%M:%S UTC')
{
    printf '#!/usr/bin/env bash\nexport AWS_DEFAULT_REGION=%q BUCKET=%q RUN_PREFIX=%q REPO_COMMIT=%q DEADLINE_UTC=%q SOURCE_MODE=%q\n' \
        "$region" "$bucket" "$prefix" "$commit" "$deadline" "$source_mode"
    tail -n +2 "$script_dir/bootstrap.sh"
} > "$user_data"
(( $(wc -c < "$user_data") <= 16 * 1024 )) || die "EC2 user data exceeds 16 KiB"
jq -r --arg run "$run" --arg deadline "$deadline" \
    '"Run \($run): $\(.cap) cap, $\(.hourly)/h incl. disk and IPv4, $\(.reserve) reserve, terminates by \($deadline)"' \
    <<< "$quote"
disk=$(jq -cn --arg root "$root" '[{DeviceName:$root,Ebs:{VolumeSize:200,VolumeType:"gp3",Encrypted:true,DeleteOnTermination:true}}]')
while IFS=$'\t' read -r subnet zone; do
    [[ $subnet == subnet-* ]] || die "Invalid subnet in $zone: $subnet"
    token=$(printf '%s\n' "$project" "$run" "$attempt" "$subnet" | sha256sum)
    token=${token%% *}
    network=$(jq -cn --arg subnet "$subnet" --arg sg "$sg" \
        '[{DeviceIndex:0,SubnetId:$subnet,Groups:[$sg],AssociatePublicIpAddress:true,DeleteOnTermination:true}]')
    for retry in 1 2 3 4 5 6; do
        (( cutoff > $(date -u +%s) + 120 )) || die "This run's dollar-cap deadline is too close to launch"
        launch_attempted=1
        if result=$(cloud ec2 run-instances --image-id "$ami" --instance-type g5.xlarge --count 1 \
            --network-interfaces "$network" --block-device-mappings "$disk" --key-name "$name" \
            --iam-instance-profile "Name=$name" --instance-initiated-shutdown-behavior terminate \
            --metadata-options HttpTokens=required,HttpEndpoint=enabled \
            --tag-specifications "ResourceType=instance,$tags" "ResourceType=volume,$tags" "ResourceType=network-interface,$tags" \
            --client-token "$token" --user-data "file://$user_data" --query 'Instances[0].InstanceId' --output text 2>&1); then
            [[ $result =~ ^i-[0-9a-f]+$ ]] || die "Unexpected launch response: $result"
            instance_id=$result
            break 2
        fi
        case "$result" in
            *"An error occurred (InsufficientInstanceCapacity) when calling the RunInstances operation"*|\
            *"An error occurred (Unsupported) when calling the RunInstances operation"*)
                launch_attempted=0
                printf 'EC2 rejected %s (%s): %s\n' "$zone" "$subnet" "$result" >&2
                break
                ;;
        esac
        [[ $result == *InvalidParameterValue* && $result == *"IAM Instance Profile"* && $retry != 6 ]] || die "$result"
        sleep 10
    done
done <<< "$candidates"
[[ -n $instance_id ]] || die "EC2 rejected all offered g5.xlarge subnets"
at=$(date -u -d "$deadline - 2 minutes" +%FT%T)
target=$(jq -cn --arg instance "$instance_id" --arg role "$watchdog_role" \
    --arg target "arn:$partition:scheduler:::aws-sdk:ec2:terminateInstances" \
    '{Arn:$target,RoleArn:$role,Input:({InstanceIds:[$instance]} | tojson),
      RetryPolicy:{MaximumEventAgeInSeconds:3600,MaximumRetryAttempts:10}}')
for retry in 1 2 3 4 5 6; do
    if scheduled=$(cloud scheduler create-schedule --name "$instance_id" --group-name "$timer_name" \
        --schedule-expression "at($at)" --schedule-expression-timezone UTC \
        --flexible-time-window Mode=OFF --target "$target" --action-after-completion DELETE 2>&1); then
        schedule_created=1
        break
    fi
    [[ $scheduled == *ValidationException* && $scheduled == *"assume"* && $retry != 6 ]] || die "$scheduled"
    sleep 10
done
printf 'Instance ID: %s\nArtifacts: s3://%s/%s/\n' "$instance_id" "$bucket" "$prefix"
create_cost_alert "$budget" || echo "Could not prepare the advisory AWS Budget; watchdog remains active." >&2
cloud ec2 wait instance-running --instance-ids "$instance_id"
ip=$(cloud ec2 describe-instances --instance-ids "$instance_id" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
printf 'Public IP: %s\n' "$ip"
