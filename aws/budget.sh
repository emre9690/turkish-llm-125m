#!/usr/bin/env bash
# shellcheck disable=SC2154

validate_cap() {
    python3 - "$1" <<'PY'
from decimal import Decimal
import re
import sys

raw = sys.argv[1]
if not re.fullmatch(r"[0-9]{1,3}(\.[0-9]{1,2})?", raw) or not Decimal(7) < Decimal(raw) <= Decimal(100):
    raise SystemExit("--max-usd must be greater than $7 and at most $100")
print(f"{Decimal(raw):.2f}")
PY
}

price_rate() {
    local unit=$1 products
    shift
    products=$(aws --region us-east-1 pricing get-products --service-code AmazonEC2 \
        --filters "Type=TERM_MATCH,Field=regionCode,Value=$region" "$@" --output json) || return 1
    jq -er --arg unit "$unit" '[
        .PriceList[] | fromjson | .terms.OnDemand[]?.priceDimensions[]? |
        select(.unit == $unit) | .pricePerUnit.USD | select(tonumber > 0)
        ] | unique | if length == 1 then .[0] else error("ambiguous or missing price") end' \
        <<< "$products"
}

runtime_quote() {
    local cap=$1 instance gp3
    if ! instance=$(price_rate Hrs \
        Type=TERM_MATCH,Field=instanceType,Value=g5.xlarge \
        Type=TERM_MATCH,Field=operatingSystem,Value=Linux \
        Type=TERM_MATCH,Field=tenancy,Value=Shared \
        Type=TERM_MATCH,Field=preInstalledSw,Value=NA \
        Type=TERM_MATCH,Field=capacitystatus,Value=Used 2>/dev/null) \
        || ! gp3=$(price_rate GB-Mo Type=TERM_MATCH,Field=volumeApiName,Value=gp3 2>/dev/null); then
        case "$region" in
            us-east-1) instance=1.006; gp3=0.08 ;;
            eu-central-1) instance=1.258; gp3=0.0952 ;;
            *) die "Pricing API unavailable; no documented fallback for $region" ;;
        esac
        printf 'Using the documented %s on-demand price fallback.\n' "$region" >&2
    fi
    python3 - "$cap" "$instance" "$gp3" <<'PY'
import json
from decimal import Decimal, ROUND_UP
import sys

cap, gpu, gp3 = map(Decimal, sys.argv[1:])
# Charge storage over a conservative 28-day month, and include public IPv4.
hourly = (gpu + gp3 * 200 / (28 * 24) + Decimal("0.005")).quantize(Decimal("0.000001"), rounding=ROUND_UP)
reserve = Decimal(7)
seconds = int((cap - reserve) / hourly * 3600)
if seconds <= 120:
    raise SystemExit("Budget leaves less than two minutes for the instance")
print(json.dumps({"cap": str(cap), "hourly": str(hourly), "reserve": str(reserve), "seconds": seconds}))
PY
}

reserve_deadline() {
    local marker=$1 quote=$2 key="$prefix/cutoff.json" result now
    now=$(date -u +%s)
    if result=$(cloud s3api get-object --bucket "$bucket" --key "$key" --expected-bucket-owner "$account" "$marker" 2>&1); then
        jq -e --argjson quote "$quote" '.cap == $quote.cap and (.hourly | tonumber) >= ($quote.hourly | tonumber)' \
            "$marker" >/dev/null || die "Run already has a different cap or a lower recorded hourly rate"
    else
        [[ $result == *NoSuchKey* || $result == *"(404)"* ]] || die "$result"
        jq --argjson now "$now" '. + {deadline: ($now + .seconds)}' <<< "$quote" > "$marker"
        cloud s3api put-object --bucket "$bucket" --key "$key" --expected-bucket-owner "$account" \
            --if-none-match '*' --body "$marker" >/dev/null
    fi
    cutoff=$(jq -er '.deadline | select(type == "number" and floor == .)' "$marker")
    (( cutoff > now + 120 )) || die "This run's dollar-cap deadline has expired; no instance was launched"
}

create_cost_alert() {
    local cap=$1 budget_name="$project-$1-usd" definition notification subscribers result
    local email=${BUDGET_ALERT_EMAIL:-} notification_args=()
    definition=$(jq -cn --arg name "$budget_name" --arg cap "$cap" --arg tag "user:project\$$project" \
        '{BudgetName:$name, BudgetLimit:{Amount:$cap,Unit:"USD"}, TimeUnit:"MONTHLY", BudgetType:"COST",
          CostFilters:{TagKeyValue:[$tag]}}') || return 1
    notification=$(jq -cn --argjson cap "$cap" \
        '{NotificationType:"ACTUAL",ComparisonOperator:"GREATER_THAN",Threshold:$cap,ThresholdType:"ABSOLUTE_VALUE"}') \
        || return 1
    if [[ -n $email ]]; then
        subscribers=$(jq -cn --arg email "$email" '[{SubscriptionType:"EMAIL",Address:$email}]') || return 1
        notification_args=(--notifications-with-subscribers "$(jq -cn --argjson notification "$notification" \
            --argjson subscribers "$subscribers" '[{Notification:$notification,Subscribers:$subscribers}]')")
    fi
    if ! result=$(cloud budgets create-budget --account-id "$account" --budget "$definition" \
        "${notification_args[@]}" 2>&1); then
        if [[ $result != *DuplicateRecordException* ]]; then
            echo "Could not create the advisory AWS Budget (permissions or billing API); watchdog remains active." >&2
            return 0
        fi
        if [[ -n $email ]]; then
            if ! result=$(cloud budgets create-notification --account-id "$account" --budget-name "$budget_name" \
                --notification "$notification" --subscribers "$subscribers" 2>&1); then
                if [[ $result != *DuplicateRecordException* ]]; then
                    echo "Could not configure the advisory AWS Budget email; watchdog remains active." >&2
                    return 0
                fi
                if ! result=$(cloud budgets create-subscriber --account-id "$account" --budget-name "$budget_name" \
                    --notification "$notification" --subscriber "$(jq -c '.[0]' <<< "$subscribers")" 2>&1) \
                    && [[ $result != *DuplicateRecordException* ]]; then
                    echo "Could not add the advisory AWS Budget email; watchdog remains active." >&2
                    return 0
                fi
            fi
        fi
    fi
    if [[ -n $email ]]; then
        printf 'Configured advisory AWS Budget and email notification: %s\n' "$budget_name"
    else
        printf 'AWS Budget %s exists; no notification recipient set (BUDGET_ALERT_EMAIL).\n' "$budget_name" >&2
    fi
}
