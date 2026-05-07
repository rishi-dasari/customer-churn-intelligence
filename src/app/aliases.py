ALIASES = {

    # =====================================================
    # Customer-Level
    # =====================================================

    "customer_id": [
        "customer_id",
        "cust_id",
        "customerID",
        "user_id",
        "account_id",
    ],

    "signup_date": [
        "signup_date",
        "created_at",
        "registration_date",
    ],

    "country": [
        "country",
        "region",
        "geo",
    ],

    "acquisition_channel": [
        "acquisition_channel",
        "channel",
        "source",
        "marketing_channel",
    ],

    # =====================================================
    # Subscription-Level
    # =====================================================

    "subscription_id": [
        "subscription_id",
        "sub_id",
        "subscriptionID",
    ],

    "start_date": [
        "start_date",
        "subscription_start",
        "activated_at",
    ],

    "end_date": [
        "end_date",
        "cancellation_date",
        "ended_at",
        "cancelled_at",
    ],

    "plan": [
        "plan",
        "tier",
        "subscription_plan",
    ],

    "monthly_price": [
        "monthly_price",
        "price",
        "amount",
        "subscription_price",
    ],

    # =====================================================
    # Event-Level
    # =====================================================

    "timestamp": [
        "timestamp",
        "event_time",
        "occurred_at",
        "created_at",
    ],

    "event_type": [
        "event_type",
        "type",
        "event_name",
        "action",
    ],

    "event_value": [
        "event_value",
        "value",
        "amount",
        "transaction_value",
    ],
}


# =========================================================
# Required Columns
# =========================================================

REQUIRED_CUSTOMERS = [
    "customer_id",
]

REQUIRED_SUBS = [
    "subscription_id",
    "customer_id",
    "start_date",
]

REQUIRED_EVENTS = [
    "customer_id",
    "timestamp",
    "event_type",
]


# =========================================================
# Alias Resolver
# =========================================================

def resolve(df, canonical):
    """
    Resolve a canonical field name
    from known aliases.
    """

    for alias in ALIASES[canonical]:

        if alias in df.columns:
            return alias

    return None