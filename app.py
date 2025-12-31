import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px


st.set_page_config(
    page_title="Domu Collections Dashboard",
    layout="wide"
)

st.title("Domu Bank — Collections Performance Dashboard")
st.caption("Call-level performance metrics for automated collections campaigns (mock dataset).")


@st.cache_data
def load_data(local_path=None):
    df = pd.read_csv(local_path)

    df.columns = df.columns.str.lower().str.strip()

    df = df.loc[:, ~df.columns.str.contains("^unnamed")].copy()

    df = df.dropna(subset=["loan_number", "target_id"], how="any").copy()

    df["category"] = df["category"].astype("string").str.lower().fillna("unknown")
    df["status"] = df["status"].astype("string").str.lower().fillna("unknown")

    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df["started_at"] = pd.to_datetime(df["started_at"], errors="coerce")
    df["call_date"] = df["created_at"].dt.date

    df["attempt"] = pd.to_numeric(df["attempt"], errors="coerce")
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")

    df["is_contact"] = df["status"].isin(["answered", "picked_up"])
    df["is_voicemail"] = df["status"].eq("voicemailed")
    df["is_failed"] = df["status"].isin(["failed", "missed"])

    payment_intent_categories = {
        "promise_to_pay",
        "willing_to_pay",
        "partial_payment_accepted",
        "wants_call_back",
        "unable_to_pay",
    }
    df["is_payment_intent"] = df["category"].isin(payment_intent_categories)
    df["is_ptp"] = df["category"].eq("promise_to_pay")

    df.loc[~df["is_contact"], "is_payment_intent"] = False
    df.loc[~df["is_contact"], "is_ptp"] = False

    return df


df = load_data(local_path="domubank_report_11272025 - Domubankreport.csv")

st.sidebar.header("Filters")

min_date = df["call_date"].min()
max_date = df["call_date"].max()

date_range = st.sidebar.date_input(
    "Call date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)


if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date


states = sorted([s for s in df["state"].dropna().unique().tolist()])
status_vals = sorted(df["status"].dropna().unique().tolist())
category_vals = sorted(df["category"].dropna().unique().tolist())

sel_states = st.sidebar.multiselect("State", options=states, default=[])
sel_status = st.sidebar.multiselect("Status", options=status_vals, default=[])
sel_category = st.sidebar.multiselect("Raw Category (optional)", options=category_vals, default=[])

attempt_min = int(np.nanmin(df["attempt"])) if df["attempt"].notna().any() else 1
attempt_max = int(np.nanmax(df["attempt"])) if df["attempt"].notna().any() else 1
attempt_range = st.sidebar.slider(
    "Attempt range",
    min_value=attempt_min,
    max_value=attempt_max,
    value=(attempt_min, attempt_max),
)


f = df.copy()
f = f[(f["call_date"] >= start_date) & (f["call_date"] <= end_date)]
f = f[(f["attempt"] >= attempt_range[0]) & (f["attempt"] <= attempt_range[1])]

if sel_states:
    f = f[f["state"].isin(sel_states)]
if sel_status:
    f = f[f["status"].isin(sel_status)]
if sel_category:
    f = f[f["category"].isin(sel_category)]


total_calls = len(f)
contacts_n = int(f["is_contact"].sum())

contact_rate = float(f["is_contact"].mean()) if total_calls else 0.0
voicemail_rate = float(f["is_voicemail"].mean()) if total_calls else 0.0
payment_intent_rate = float(f.loc[f["is_contact"], "is_payment_intent"].mean()) if contacts_n else 0.0
ptp_rate = float(f.loc[f["is_contact"], "is_ptp"].mean()) if contacts_n else 0.0

intent_n = int(f.loc[f["is_contact"], "is_payment_intent"].sum()) if contacts_n else 0
ptp_n = int(f.loc[f["is_contact"], "is_ptp"].sum()) if contacts_n else 0

def pct(x: float) -> str:
    return f"{x*100:.1f}%"


c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Calls", f"{total_calls:,}")
c2.metric("Contact Rate", pct(contact_rate))
c3.metric("Voicemail Rate", pct(voicemail_rate))
c4.metric("Payment Intent Signals (among contacts)", pct(payment_intent_rate))
c5.metric("Promise-to-Pay (among contacts)", pct(ptp_rate))

st.caption("Note: Dataset is call-level only; payment metrics are inferred from intent labels (no Payments table available).")

st.divider()


funnel_df = pd.DataFrame({
    "stage": ["Calls", "Contacts", "Payment Intent Signals", "Promise-to-Pay"],
    "count": [total_calls, contacts_n, intent_n, ptp_n]
})

fig_funnel = px.funnel(
    funnel_df,
    x="count",
    y="stage",
    title="Collections Funnel (Call → Contact → Intent → Commitment)"
)
fig_funnel.update_xaxes(title="Count")
fig_funnel.update_yaxes(title="Stage")

st.plotly_chart(fig_funnel, use_container_width=True)


left, right = st.columns(2)

daily = (
    f.groupby("call_date")
     .agg(
         calls=("loan_number", "size"),
         contact_rate=("is_contact", "mean"),
     )
     .reset_index()
     .sort_values("call_date")
)

fig_calls = px.line(daily, x="call_date", y="calls", markers=True, title="Daily Call Volume")
fig_calls.update_xaxes(title="Call Date")
fig_calls.update_yaxes(title="Calls")
fig_contact = px.line(daily, x="call_date", y="contact_rate", markers=True, title="Daily Contact Rate")
fig_contact.update_xaxes(title="Call Date")
fig_contact.update_yaxes(title="Contact Rate")
fig_contact.update_yaxes(tickformat=".0%")

left.plotly_chart(fig_calls, use_container_width=True)
right.plotly_chart(fig_contact, use_container_width=True)

st.divider()


category_map = {
    "no_answer": "No Contact",
    "voicemail": "No Contact",

    "no_information": "No Info / Blocked",
    "wrong_person": "No Info / Blocked",
    "do_not_call": "No Info / Blocked",

    "hung_up_early": "Low Engagement",
    "unknown": "Low Engagement",

    "promise_to_pay": "Payment Intent",
    "willing_to_pay": "Payment Intent",
    "partial_payment_accepted": "Payment Intent",
    "wants_call_back": "Payment Intent",
    "unable_to_pay": "Payment Intent",

    "questions_for_agent": "Other",
}

f["category_group"] = f["category"].map(category_map).fillna("Other")

group_order = ["No Contact", "No Info / Blocked", "Low Engagement", "Payment Intent", "Other"]

cat = (
    f["category_group"]
    .value_counts()
    .reindex(group_order)
    .fillna(0)
    .reset_index()
)

cat.columns = ["category_group", "count"]

cat["pct"] = cat["count"] / cat["count"].sum()
    
fig_cat = px.bar(
    cat,
    x="count",
    y="category_group",
    orientation="h",
    title="Where Calls Break Down (Grouped Outcomes)",
    text=cat["pct"].map(lambda x: f"{x*100:.1f}%")
)
fig_cat.update_traces(textposition="outside")
fig_cat.update_xaxes(title="Count")
fig_cat.update_yaxes(title="Category Group")

st.plotly_chart(fig_cat, use_container_width=True)


with st.expander("What do these outcome groups mean?"):
    st.markdown("""
**No Contact**  
Calls where we did not reach a person (e.g., no answer or voicemail).

**No Info / Blocked**  
Calls where the agent could not proceed due to missing/incorrect party or compliance constraints
(e.g., wrong person, do-not-call, no information).

**Low Engagement**  
Reached a person but the conversation ended before meaningful progress
(e.g., hung up early, unclear/unknown outcome).

**Payment Intent**  
Reached a person and the interaction contained a payment-related signal
(e.g., promise to pay, willing to pay, wants call back, partial payment, unable to pay).

**Other**  
Everything else that doesn't fit neatly into the above (e.g., questions for agent).
""")

    st.write("**Raw category mapping used:**")
    mapping_df = (
        pd.DataFrame({"raw_category": list(category_map.keys()), "group": list(category_map.values())})
        .sort_values(["group", "raw_category"])
    )
    st.dataframe(mapping_df, use_container_width=True)
    


att = (
    f.groupby("attempt")
     .agg(
         calls=("loan_number", "size"),
         contact_rate=("is_contact", "mean"),
     )
     .reset_index()
     .sort_values("attempt")
)

fig_att = px.bar(
    att,
    x="attempt",
    y="contact_rate",
    title="Contact Rate by Attempt (with Call Volume)"
)
fig_att.update_yaxes(tickformat=".0%", title="Contact rate")
fig_att.update_xaxes(title="Attempt Number")
fig_att.update_yaxes(title="Contact Rate")

# Add call volume as labels
fig_att.update_traces(text=att["calls"], textposition="outside")
fig_att.update_layout(uniformtext_minsize=8, uniformtext_mode="hide")

st.plotly_chart(fig_att, use_container_width=True)

st.divider()


st.subheader("Call-level Drill-down")
st.caption("Use filters to narrow results. This supports auditability and root-cause investigation.")

show_cols = [
    "loan_number", "created_at", "started_at", "attempt", "state",
    "status", "category", "duration", "end_reason",
    "is_contact", "is_voicemail", "is_failed", "is_payment_intent", "is_ptp"
]

# Guard in case some columns are missing in future files
show_cols = [c for c in show_cols if c in f.columns]

st.dataframe(
    f[show_cols].sort_values("created_at", ascending=False),
    use_container_width=True
)

with st.expander("Data quality notes (enforced invariants)"):
    st.write(
        "- Enforced business invariant: payment intent and PTP can only occur when a call actually made contact "
        "(status in answered/picked_up). This prevents inflated conversion metrics due to mislabeled rows.\n"
        "- Missing transcript/summary/recording_url is expected on failed/missed calls."
    )