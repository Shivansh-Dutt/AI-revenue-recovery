# ============================================================
# AI REVENUE RECOVERY — SYNTHETIC DATA GENERATOR
# Generates a realistic environment for training and evaluating
# a revenue recovery agent.
# ============================================================

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------

SEED = 42
N_CUSTOMERS = 8000
N_EVENTS = 20000

rng = np.random.default_rng(SEED)

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

TODAY = datetime(2026, 8, 25)

EVENT_TYPES = [
    "payment_failure",
    "checkout_abandonment",
    "subscription_failure",
    "overdue_invoice"
]

ACTIONS = [
    "retry_payment",
    "send_reminder",
    "send_payment_link",
    "voice_call",
    "human_escalation",
    "wait"
]

# Approximate operational cost of each intervention
ACTION_COST = {
    "retry_payment": 5,
    "send_reminder": 2,
    "send_payment_link": 3,
    "voice_call": 25,
    "human_escalation": 150,
    "wait": 0
}

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def random_date(start_date, end_date, n):
    start_ts = pd.Timestamp(start_date).value // 10**9
    end_ts = pd.Timestamp(end_date).value // 10**9

    timestamps = rng.integers(start_ts, end_ts, n)

    return pd.to_datetime(timestamps, unit="s")


# ============================================================
# 1. CUSTOMER GENERATION
# ============================================================

customer_ids = [
    f"CUST_{i:06d}"
    for i in range(1, N_CUSTOMERS + 1)
]

customer_type = rng.choice(
    ["B2C", "SMB", "Enterprise"],
    size=N_CUSTOMERS,
    p=[0.75, 0.20, 0.05]
)

tenure_days = np.clip(
    rng.gamma(shape=2.5, scale=180, size=N_CUSTOMERS),
    30,
    2500
).astype(int)

monthly_spend = np.where(
    customer_type == "B2C",
    rng.lognormal(mean=6.7, sigma=0.7, size=N_CUSTOMERS),

    np.where(
        customer_type == "SMB",
        rng.lognormal(mean=9.0, sigma=0.8, size=N_CUSTOMERS),
        rng.lognormal(mean=11.0, sigma=0.7, size=N_CUSTOMERS)
    )
)

monthly_spend = np.round(monthly_spend, 2)

lifetime_value = (
    monthly_spend *
    np.maximum(1, tenure_days / 30) *
    rng.uniform(0.7, 1.3, N_CUSTOMERS)
)

payment_success_rate = np.clip(
    rng.beta(15, 2, size=N_CUSTOMERS),
    0.20,
    0.999
)

customer_risk_score = np.clip(
    1 - payment_success_rate +
    rng.normal(0, 0.08, N_CUSTOMERS),
    0,
    1
)

preferred_language = rng.choice(
    ["english", "hinglish", "hindi"],
    size=N_CUSTOMERS,
    p=[0.55, 0.35, 0.10]
)

contact_preference = rng.choice(
    ["email", "sms", "whatsapp", "voice"],
    size=N_CUSTOMERS,
    p=[0.30, 0.20, 0.35, 0.15]
)

customers = pd.DataFrame({
    "customer_id": customer_ids,
    "customer_type": customer_type,
    "tenure_days": tenure_days,
    "monthly_spend": monthly_spend,
    "lifetime_value": lifetime_value,
    "payment_success_rate": payment_success_rate,
    "customer_risk_score": customer_risk_score,
    "preferred_language": preferred_language,
    "contact_preference": contact_preference
})

customers.to_csv(
    f"{DATA_DIR}/customers.csv",
    index=False
)


# ============================================================
# 2. REVENUE-RISK EVENT GENERATION
# ============================================================

event_customer_idx = rng.integers(
    0,
    N_CUSTOMERS,
    N_EVENTS
)

event_customers = customers.iloc[
    event_customer_idx
].reset_index(drop=True)

event_ids = [
    f"EVT_{i:07d}"
    for i in range(1, N_EVENTS + 1)
]

event_type = rng.choice(
    EVENT_TYPES,
    size=N_EVENTS,
    p=[0.35, 0.20, 0.25, 0.20]
)

event_dates = random_date(
    TODAY - timedelta(days=365),
    TODAY,
    N_EVENTS
)

amount_multiplier = np.where(
    event_type == "checkout_abandonment",
    rng.uniform(0.5, 3.0, N_EVENTS),

    np.where(
        event_type == "overdue_invoice",
        rng.uniform(1.0, 8.0, N_EVENTS),
        rng.uniform(0.5, 2.0, N_EVENTS)
    )
)

amount_at_risk = (
    event_customers["monthly_spend"].values *
    amount_multiplier
)

amount_at_risk = np.clip(
    amount_at_risk,
    100,
    500000
).round(2)

payment_method = rng.choice(
    ["card", "upi", "bank_transfer", "wallet"],
    size=N_EVENTS,
    p=[0.40, 0.35, 0.15, 0.10]
)

failure_code = []

for et, pm in zip(event_type, payment_method):

    if et == "payment_failure":
        failure_code.append(
            rng.choice(
                [
                    "insufficient_funds",
                    "network_error",
                    "expired_card",
                    "bank_decline",
                    "gateway_timeout"
                ],
                p=[0.35, 0.15, 0.10, 0.25, 0.15]
            )
        )

    elif et == "subscription_failure":
        failure_code.append(
            rng.choice(
                [
                    "insufficient_funds",
                    "expired_card",
                    "bank_decline",
                    "mandate_failed"
                ]
            )
        )

    elif et == "checkout_abandonment":
        failure_code.append(
            rng.choice(
                [
                    "price_concern",
                    "payment_friction",
                    "technical_issue",
                    "comparison_shopping"
                ]
            )
        )

    else:
        failure_code.append(
            rng.choice(
                [
                    "invoice_dispute",
                    "cash_flow_issue",
                    "forgotten_invoice",
                    "approval_delay"
                ]
            )
        )

failure_code = np.array(failure_code)

previous_retry_count = rng.choice(
    [0, 1, 2, 3],
    size=N_EVENTS,
    p=[0.55, 0.25, 0.15, 0.05]
)

previous_contact_attempts = rng.choice(
    [0, 1, 2, 3, 4],
    size=N_EVENTS,
    p=[0.45, 0.25, 0.15, 0.10, 0.05]
)

days_since_event = (
    TODAY.date() -
    pd.to_datetime(event_dates).date
).astype("timedelta64[D]").astype(int)

days_since_event = np.clip(
    days_since_event,
    0,
    365
)

events = pd.DataFrame({

    "event_id": event_ids,

    "customer_id":
        event_customers["customer_id"].values,

    "event_date":
        event_dates,

    "event_type":
        event_type,

    "amount_at_risk":
        amount_at_risk,

    "payment_method":
        payment_method,

    "failure_code":
        failure_code,

    "previous_retry_count":
        previous_retry_count,

    "previous_contact_attempts":
        previous_contact_attempts,

    "days_since_event":
        days_since_event

})

# Merge customer features
events = events.merge(
    customers,
    on="customer_id",
    how="left"
)

events.to_csv(
    f"{DATA_DIR}/revenue_events.csv",
    index=False
)


# ============================================================
# 3. INTERVENTION OUTCOME SIMULATOR
# Creates historical action/outcome data.
# ============================================================

records = []

for _, row in events.iterrows():

    for action in ACTIONS:

        # -----------------------------
        # BASE RECOVERY PROBABILITY
        # -----------------------------

        base_logit = -0.6

        # Good historical payers are easier to recover
        base_logit += (
            2.2 *
            (row["payment_success_rate"] - 0.7)
        )

        # Lower-risk customers are easier to recover
        base_logit -= (
            1.2 *
            row["customer_risk_score"]
        )

        # Long-term customers are more recoverable
        base_logit += (
            0.00025 *
            min(row["tenure_days"], 1500)
        )

        # Higher value customers have slightly higher recovery
        base_logit += (
            0.000003 *
            min(row["lifetime_value"], 300000)
        )

        # Recovery becomes harder over time
        base_logit -= (
            0.012 *
            min(row["days_since_event"], 90)
        )

        # Too many contact attempts reduce success
        base_logit -= (
            0.20 *
            row["previous_contact_attempts"]
        )

        # Too many retries reduce success
        base_logit -= (
            0.15 *
            row["previous_retry_count"]
        )

        # -----------------------------
        # EVENT TYPE EFFECT
        # -----------------------------

        if row["event_type"] == "payment_failure":
            base_logit += 0.45

        elif row["event_type"] == "subscription_failure":
            base_logit += 0.20

        elif row["event_type"] == "checkout_abandonment":
            base_logit -= 0.25

        elif row["event_type"] == "overdue_invoice":
            base_logit -= 0.35

        # -----------------------------
        # FAILURE CAUSE
        # -----------------------------

        if row["failure_code"] == "network_error":
            base_logit += 0.40

        elif row["failure_code"] == "gateway_timeout":
            base_logit += 0.30

        elif row["failure_code"] == "insufficient_funds":
            base_logit -= 0.20

        elif row["failure_code"] == "expired_card":
            base_logit -= 0.10

        elif row["failure_code"] == "invoice_dispute":
            base_logit -= 0.70

        elif row["failure_code"] == "cash_flow_issue":
            base_logit -= 0.50

        # -----------------------------
        # ACTION EFFECTS
        # -----------------------------

        action_effect = 0

        if action == "retry_payment":

            if row["event_type"] in [
                "payment_failure",
                "subscription_failure"
            ]:
                action_effect += 0.80

            if row["failure_code"] in [
                "network_error",
                "gateway_timeout"
            ]:
                action_effect += 0.70

            if row["failure_code"] == "insufficient_funds":
                action_effect -= 0.50

            if row["previous_retry_count"] >= 2:
                action_effect -= 0.80


        elif action == "send_reminder":

            action_effect += 0.30

            if row["event_type"] == "overdue_invoice":
                action_effect += 0.35

            if row["previous_contact_attempts"] >= 2:
                action_effect -= 0.40


        elif action == "send_payment_link":

            action_effect += 0.55

            if row["event_type"] == "checkout_abandonment":
                action_effect += 0.50

            if row["contact_preference"] in [
                "sms",
                "whatsapp"
            ]:
                action_effect += 0.25


        elif action == "voice_call":

            action_effect += 0.40

            if row["amount_at_risk"] > 5000:
                action_effect += 0.35

            if row["preferred_language"] in [
                "hinglish",
                "hindi"
            ]:
                action_effect += 0.25

            if row["customer_type"] == "Enterprise":
                action_effect += 0.20


        elif action == "human_escalation":

            action_effect += 0.25

            if row["amount_at_risk"] > 10000:
                action_effect += 0.60

            if row["failure_code"] == "invoice_dispute":
                action_effect += 0.50

            if row["customer_type"] in [
                "SMB",
                "Enterprise"
            ]:
                action_effect += 0.35


        elif action == "wait":

            action_effect -= 0.20

            if row["failure_code"] == "insufficient_funds":
                action_effect += 0.35

            if row["previous_contact_attempts"] >= 2:
                action_effect += 0.20

        # -----------------------------
        # FINAL RECOVERY PROBABILITY
        # -----------------------------

        recovery_probability = sigmoid(
            base_logit + action_effect
        )

        recovery_probability = np.clip(
            recovery_probability,
            0.01,
            0.99
        )

        # -----------------------------
        # SIMULATE ACTUAL OUTCOME
        # -----------------------------

        recovered = rng.binomial(
            1,
            recovery_probability
        )

        # Partial recovery is possible
        if recovered:

            recovery_fraction = rng.beta(
                8,
                1.5
            )

            amount_recovered = (
                row["amount_at_risk"] *
                recovery_fraction
            )

        else:
            amount_recovered = 0

        amount_recovered = round(
            amount_recovered,
            2
        )

        action_cost = ACTION_COST[action]

        net_recovered_value = (
            amount_recovered -
            action_cost
        )

        records.append({

            "event_id":
                row["event_id"],

            "customer_id":
                row["customer_id"],

            "event_type":
                row["event_type"],

            "failure_code":
                row["failure_code"],

            "amount_at_risk":
                row["amount_at_risk"],

            "payment_success_rate":
                row["payment_success_rate"],

            "customer_risk_score":
                row["customer_risk_score"],

            "tenure_days":
                row["tenure_days"],

            "lifetime_value":
                row["lifetime_value"],

            "preferred_language":
                row["preferred_language"],

            "contact_preference":
                row["contact_preference"],

            "previous_retry_count":
                row["previous_retry_count"],

            "previous_contact_attempts":
                row["previous_contact_attempts"],

            "days_since_event":
                row["days_since_event"],

            "action":
                action,

            "action_cost":
                action_cost,

            "true_recovery_probability":
                recovery_probability,

            "recovered":
                recovered,

            "amount_recovered":
                amount_recovered,

            "net_recovered_value":
                net_recovered_value
        })

outcomes = pd.DataFrame(records)

outcomes.to_csv(
    f"{DATA_DIR}/intervention_outcomes.csv",
    index=False
)


# ============================================================
# 4. CREATE A SINGLE HISTORICAL TRAINING DATASET
# IMPORTANT:
# Simulate historical behavior policy.
#
# We should NOT train on all 6 actions as if every customer
# received every action. That would create unrealistic leakage.
# ============================================================

historical_policy = []

for _, row in events.iterrows():

    if row["event_type"] == "payment_failure":

        probs = [
            0.40,  # retry
            0.15,  # reminder
            0.15,  # payment link
            0.10,  # voice
            0.05,  # human
            0.15   # wait
        ]

    elif row["event_type"] == "checkout_abandonment":

        probs = [
            0.05,
            0.25,
            0.45,
            0.10,
            0.00,
            0.15
        ]

    elif row["event_type"] == "subscription_failure":

        probs = [
            0.40,
            0.20,
            0.10,
            0.10,
            0.05,
            0.15
        ]

    else:

        probs = [
            0.05,
            0.35,
            0.15,
            0.15,
            0.20,
            0.10
        ]

    chosen_action = rng.choice(
        ACTIONS,
        p=probs
    )

    historical_policy.append(
        chosen_action
    )

events["historical_action"] = historical_policy

historical_data = events.merge(
    outcomes[
        [
            "event_id",
            "action",
            "action_cost",
            "recovered",
            "amount_recovered",
            "net_recovered_value",
            "true_recovery_probability"
        ]
    ],
    left_on=[
        "event_id",
        "historical_action"
    ],
    right_on=[
        "event_id",
        "action"
    ],
    how="left"
)

historical_data = historical_data.drop(
    columns=["action"]
)

historical_data = historical_data.rename(
    columns={
        "historical_action": "action_taken"
    }
)

historical_data.to_csv(
    f"{DATA_DIR}/historical_recovery_data.csv",
    index=False
)


# ============================================================
# 5. SUMMARY
# ============================================================

print("=" * 70)
print("AI REVENUE RECOVERY — SYNTHETIC DATA GENERATED")
print("=" * 70)

print(f"\nCustomers: {len(customers):,}")
print(f"Revenue-risk events: {len(events):,}")
print(f"Counterfactual intervention outcomes: {len(outcomes):,}")
print(f"Historical training records: {len(historical_data):,}")

print("\nEVENT DISTRIBUTION")
print(
    events["event_type"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nACTION DISTRIBUTION")
print(
    historical_data["action_taken"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nHISTORICAL RECOVERY RATE")
print(
    historical_data["recovered"]
    .mean()
    .round(4)
)

print("\nTOTAL REVENUE AT RISK")
print(
    f"₹{historical_data['amount_at_risk'].sum():,.2f}"
)

print("\nTOTAL HISTORICAL RECOVERED")
print(
    f"₹{historical_data['amount_recovered'].sum():,.2f}"
)

print("\nRECOVERY RATE BY ACTION")
print(
    historical_data
    .groupby("action_taken")["recovered"]
    .mean()
    .sort_values(ascending=False)
    .round(3)
)

print("\nFILES CREATED")
for file in [
    "customers.csv",
    "revenue_events.csv",
    "intervention_outcomes.csv",
    "historical_recovery_data.csv"
]:
    print(f"  ✓ {DATA_DIR}/{file}")

print("=" * 70)