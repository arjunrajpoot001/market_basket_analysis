import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

st.set_page_config(page_title="Market Basket Analysis", page_icon="🛒", layout="wide")

st.title("Market basket insights", icon=":material/shopping_bag:")
st.caption(
    "Turn transaction data into clear product pairings, useful rules, and faster decisions."
)

SAMPLE_DATA = Path(__file__).resolve().parent / "data" / "Groceries_dataset.csv"

def normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df

from preprocessing import prepare_transactions

def make_matrix(transactions):
    encoder = TransactionEncoder()
    encoded = encoder.fit(transactions).transform(transactions)
    return pd.DataFrame(encoded, columns=encoder.columns_)

def itemset_label(items):
    return ", ".join(sorted(map(str, items)))

def run_mining(matrix, algorithm, min_support):
    start = time.perf_counter()
    if algorithm == "Apriori":
        itemsets = apriori(matrix, min_support=min_support, use_colnames=True, low_memory=True)
    else:
        itemsets = fpgrowth(matrix, min_support=min_support, use_colnames=True)
    elapsed = time.perf_counter() - start
    return itemsets, elapsed

def safe_rules(itemsets, metric, threshold):
    if itemsets.empty:
        return pd.DataFrame()
    try:
        try:
            rules = association_rules(itemsets, num_itemsets=st.session_state.get("transaction_count"),
                                      metric=metric, min_threshold=threshold)
        except TypeError:
            rules = association_rules(itemsets, metric=metric, min_threshold=threshold)
        if rules.empty:
            return rules
        rules = rules.copy()
        rules["Antecedents"] = rules["antecedents"].apply(itemset_label)
        rules["Consequents"] = rules["consequents"].apply(itemset_label)
        rules["Rule"] = rules["Antecedents"] + " → " + rules["Consequents"]
        return rules.sort_values(["lift", "confidence", "support"], ascending=False)
    except (ValueError, KeyError):
        return pd.DataFrame()

with st.sidebar:
    st.header("Analysis setup", icon=":material/tune:")
    uploaded = st.file_uploader("Upload transaction data (CSV)", type=["csv"])
    st.caption("Use one row per purchased item, with a transaction ID and product name.")
    if uploaded:
        raw = pd.read_csv(uploaded)
    else:
        raw = pd.read_csv(SAMPLE_DATA)
        if {"Member_number", "Date", "itemDescription"}.issubset(raw.columns):
            raw["TransactionID"] = (
                raw["Member_number"].astype(str) + "_" + raw["Date"].astype(str)
            )
        st.caption("Using the built-in grocery demo dataset.")
    raw = normalize_columns(raw)
    st.subheader("Map your columns")
    cols = list(raw.columns)
    transaction_candidates = ("TransactionID", "transaction_id", "Transaction ID")
    item_candidates = ("Item", "itemDescription", "item", "Product")
    default_tx = next(
        (cols.index(name) for name in transaction_candidates if name in cols), 0
    )
    default_item = next(
        (cols.index(name) for name in item_candidates if name in cols),
        min(1, len(cols) - 1),
    )
    with st.form("analysis_controls", border=True):
        tx_col = st.selectbox("Transaction ID column", cols, index=default_tx)
        item_col = st.selectbox("Product/item column", cols, index=default_item)
        st.markdown("**Rule thresholds**")
        min_support = st.slider(
            "Minimum support", 0.01, 0.80, 0.10, 0.01,
            help="Keep product combinations that occur in at least this share of baskets.",
        )
        min_confidence = st.slider(
            "Minimum confidence", 0.05, 1.00, 0.30, 0.05,
            help="Keep rules that meet this minimum chance of seeing the consequent.",
        )
        min_lift = st.slider(
            "Minimum lift", 0.1, 5.0, 1.0, 0.1,
            help="Lift above 1 means the products co-occur more often than independence would suggest.",
        )
        algorithm = st.radio("Primary algorithm", ["Apriori", "FP-Growth"], horizontal=True)
        run = st.form_submit_button(
            "Run analysis", type="primary", icon=":material/play_arrow:",
            width="stretch",
        )

if not raw.empty and tx_col != item_col:
    transactions = prepare_transactions(raw, tx_col, item_col)
else:
    transactions = []

if not transactions:
    st.error("No valid transactions found. Check the selected columns and uploaded CSV.")
    st.stop()

matrix = make_matrix(transactions)
st.session_state["transaction_count"] = len(transactions)
data_signature = hashlib.sha256(
    pd.util.hash_pandas_object(raw[[tx_col, item_col]], index=True).values.tobytes()
).hexdigest()
cache = st.session_state.get("analysis_cache")
needs_analysis = (
    run
    or cache is None
    or cache.get("data_signature") != data_signature
    or cache["algorithm"] != algorithm
    or cache["support"] != min_support
    or cache["confidence"] != min_confidence
    or cache["lift"] != min_lift
)

if needs_analysis:
    with st.spinner("Analyzing baskets and generating association rules..."):
        apriori_sets, apriori_time = run_mining(matrix, "Apriori", min_support)
        fp_sets, fp_time = run_mining(matrix, "FP-Growth", min_support)
        chosen_sets = apriori_sets if algorithm == "Apriori" else fp_sets
        rules = safe_rules(chosen_sets, "confidence", min_confidence)
        if not rules.empty:
            rules = rules[rules["lift"] >= min_lift]
    st.session_state.analysis_cache = {
        "apriori_sets": apriori_sets, "fp_sets": fp_sets,
        "apriori_time": apriori_time, "fp_time": fp_time,
        "rules": rules, "algorithm": algorithm, "support": min_support,
        "confidence": min_confidence, "lift": min_lift,
        "data_signature": data_signature,
    }

cache = st.session_state.analysis_cache
apriori_sets, fp_sets = cache["apriori_sets"], cache["fp_sets"]
rules = cache["rules"]
chosen_sets = apriori_sets if algorithm == "Apriori" else fp_sets
st.caption(
    f"{'Uploaded CSV' if uploaded else 'Sample dataset'} · {len(raw):,} rows · "
    f"{len(transactions):,} baskets · {matrix.shape[1]:,} distinct products"
)

tabs = st.tabs([
    "Overview", "Association rules", "Product correlation",
    "Rule filters", "Algorithm benchmark", "Data",
])

with tabs[0]:
    c1,c2,c3,c4 = st.columns(4)
    c1.metric(
        "Baskets analyzed", f"{len(transactions):,}", border=True,
        help="Each transaction ID is treated as one shopping basket.",
    )
    c2.metric(
        "Products", f"{matrix.shape[1]:,}", border=True,
        help="Distinct products found in the selected item column.",
    )
    c3.metric(
        "Frequent combinations", f"{len(chosen_sets):,}", border=True,
        help=f"Itemsets meeting the {min_support:.0%} minimum support threshold.",
    )
    c4.metric(
        "Qualifying rules", f"{len(rules):,}", border=True,
        help="Rules meeting the selected confidence and lift thresholds.",
    )
    st.subheader("What appears in the same basket?", icon=":material/bar_chart:")
    st.caption(
        "Support is the percentage of baskets containing a product or combination. "
        "A high support means it is common in this dataset, not that it causes another purchase."
    )
    if chosen_sets.empty:
        st.warning("No frequent itemsets found. Lower the minimum support.")
    else:
        top = chosen_sets.copy()
        top["Itemset"] = top["itemsets"].apply(itemset_label)
        top["Product count"] = top["itemsets"].apply(len)
        most_common = top.sort_values("support", ascending=False).iloc[0]
        st.info(
            f"Most common itemset: **{most_common['Itemset']}** — found in "
            f"**{most_common['support']:.1%}** of baskets."
        )
        chart_col, count_col = st.columns([1, 1])
        with chart_col:
            ranking = st.selectbox(
                "Rank itemsets by", ["Basket share", "Number of products"]
            )
        with count_col:
            result_count = st.slider(
                "Itemsets to show", min_value=5, max_value=25, value=15, step=5
            )
        value_column = "support" if ranking == "Basket share" else "Product count"
        top = top.sort_values(
            [value_column, "support"], ascending=[False, False]
        ).head(result_count)
        fig = px.bar(
            top.sort_values(value_column),
            x=value_column,
            y="Itemset",
            orientation="h",
            title="Frequent products and combinations",
            text_auto=".1%" if value_column == "support" else True,
        )
        fig.update_layout(
            yaxis_title="",
            xaxis_title="Share of baskets" if value_column == "support" else "Products in itemset",
            xaxis_tickformat=".0%" if value_column == "support" else None,
            height=480,
        )
        st.plotly_chart(fig, width="stretch")
        top_display = top[["Itemset", "support"]].rename(columns={"support": "Support"})
        st.dataframe(
            top_display,
            column_config={
                "Support": st.column_config.NumberColumn(
                    "Support", format="percent",
                    help="Share of all baskets containing the itemset.",
                ),
            },
            width="stretch", hide_index=True,
        )

with tabs[1]:
    st.subheader(f"Products associated with {algorithm}")
    st.caption(
        "A → B means baskets containing A also contain B at the shown confidence. "
        "This is an association, not proof that buying A causes B."
    )
    if rules.empty:
        st.info("No rules meet the selected thresholds. Try lowering confidence, lift or support.")
    else:
        display = rules[["Antecedents","Consequents","support","confidence","lift"]].copy()
        display.columns = ["If customer buys", "Then likely to buy", "Support", "Confidence", "Lift"]
        st.dataframe(
            display,
            column_config={
                "Support": st.column_config.NumberColumn("Support", format="percent"),
                "Confidence": st.column_config.NumberColumn("Confidence", format="percent"),
                "Lift": st.column_config.NumberColumn(
                    "Lift", format="%.2f",
                    help="Above 1 means the combination is more common than expected if products were independent.",
                ),
            },
            width="stretch", hide_index=True,
        )
        fig = px.scatter(rules, x="support", y="confidence", size="lift", color="lift",
                         hover_data=["Rule"], title="Rule strength: support vs confidence")
        fig.update_layout(
            xaxis_title="Share of baskets (support)", xaxis_tickformat=".0%",
            yaxis_title="Chance of consequent given antecedent (confidence)",
            yaxis_tickformat=".0%",
        )
        st.plotly_chart(fig, width="stretch")
        st.download_button("Download association rules",
                           rules[["Antecedents","Consequents","support","confidence","lift"]].to_csv(index=False),
                           "association_rules.csv", "text/csv",
                           icon=":material/download:", width="stretch")
    with st.expander("Understand the rule metrics"):
        st.markdown("""
        - **Support:** fraction of transactions containing both the antecedent and consequent.
        - **Confidence:** probability of seeing the consequent in transactions that contain the antecedent.
        - **Lift:** confidence divided by the consequent's overall support. Lift above 1 indicates positive association; below 1 indicates negative association relative to independence.
        - These metrics describe patterns in the selected data; they do not establish cause and effect.
        """)

with tabs[2]:
    st.subheader("Which products move together?")
    st.caption(
        "The heatmap shows Pearson/phi correlation between product presence in baskets. "
        "Positive values co-occur more; negative values tend not to appear together."
    )
    min_product_frequency = st.slider("Minimum product transaction count", 1, max(2, len(transactions)), 2, key="corr_freq")
    counts = matrix.sum().sort_values(ascending=False)
    selected_products = counts[counts >= min_product_frequency].index.tolist()
    if len(selected_products) >= 2:
        corr = matrix[selected_products].corr().fillna(0)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Product presence correlation (phi coefficient)")
        st.plotly_chart(fig, width="stretch")
        pairs = []
        for i, a in enumerate(selected_products):
            for b in selected_products[i+1:]:
                pairs.append((a,b,corr.loc[a,b]))
        pair_df = pd.DataFrame(pairs, columns=["Product A","Product B","Correlation"])
        pair_df["Absolute correlation"] = pair_df["Correlation"].abs()
        st.subheader("Strongest correlated product pairs")
        st.dataframe(
            pair_df.sort_values("Absolute correlation", ascending=False).head(15).drop(columns="Absolute correlation"),
            column_config={
                "Correlation": st.column_config.NumberColumn("Correlation", format="%.2f"),
            },
            width="stretch", hide_index=True,
        )
    else:
        st.info("Not enough products meet this frequency threshold.")

with tabs[3]:
    st.subheader("Find rules involving selected products")
    st.caption("Filter the generated rules to those that mention one or more products you choose.")
    all_products = sorted(matrix.columns.tolist())
    selected = st.multiselect("Select product(s) to constrain the rules", all_products)
    direction = st.selectbox("Where must selected products appear?", ["Either side", "Antecedent (IF side)", "Consequent (THEN side)"])
    if rules.empty:
        st.info("Generate association rules first by adjusting the thresholds.")
    elif not selected:
        st.info("Choose one or more products to filter the rules.")
    else:
        selected_set = set(selected)
        def matches(row):
            left, right = set(row["antecedents"]), set(row["consequents"])
            if direction.startswith("Antecedent"):
                return bool(left & selected_set)
            if direction.startswith("Consequent"):
                return bool(right & selected_set)
            return bool((left | right) & selected_set)
        constrained = rules[rules.apply(matches, axis=1)]
        st.metric("Rules matching constraints", len(constrained))
        if constrained.empty:
            st.warning("No rules match these constraints. Try a different product or direction.")
        else:
            constrained_display = constrained[
                ["Antecedents","Consequents","support","confidence","lift"]
            ].copy()
            constrained_display.columns = [
                "If customer buys", "Then likely to buy", "Support", "Confidence", "Lift"
            ]
            st.dataframe(
                constrained_display,
                column_config={
                    "Support": st.column_config.NumberColumn("Support", format="percent"),
                    "Confidence": st.column_config.NumberColumn("Confidence", format="percent"),
                    "Lift": st.column_config.NumberColumn("Lift", format="%.2f"),
                },
                width="stretch", hide_index=True,
            )
            st.download_button("Download constrained rules",
                               constrained[["Antecedents","Consequents","support","confidence","lift"]].to_csv(index=False),
                               "constrained_rules.csv", "text/csv",
                               icon=":material/download:", width="stretch")

with tabs[4]:
    st.subheader("Compare the mining algorithms")
    st.caption("Both algorithms process the same baskets with the same minimum support threshold.")
    comparison = pd.DataFrame({
        "Algorithm": ["Apriori", "FP-Growth"],
        "Execution time (seconds)": [cache["apriori_time"], cache["fp_time"]],
        "Frequent itemsets": [len(apriori_sets), len(fp_sets)]
    })
    c1,c2 = st.columns(2)
    c1.metric("Apriori runtime", f"{cache['apriori_time']:.6f} s")
    c2.metric("FP-Growth runtime", f"{cache['fp_time']:.6f} s")
    fig = px.bar(comparison, x="Algorithm", y="Execution time (seconds)", color="Algorithm",
                 title="Execution time comparison", text_auto=".6f")
    st.plotly_chart(fig, width="stretch")
    fig2 = px.bar(comparison, x="Algorithm", y="Frequent itemsets", color="Algorithm",
                  title="Frequent itemset count", text_auto=True)
    st.plotly_chart(fig2, width="stretch")
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.caption("Runtime depends on hardware, dataset size, support threshold and implementation. Repeat runs for more reliable benchmarking.")

with tabs[5]:
    st.subheader("Inspect the transaction data")
    st.caption("Review the uploaded or demo rows and the cleaned basket representation used for mining.")
    left,right = st.columns(2)
    left.metric("Valid transaction rows", len(raw.dropna(subset=[tx_col,item_col])))
    right.metric("Unique transactions", len(transactions))
    st.dataframe(raw.head(100), width="stretch", hide_index=True)
    st.subheader("Basket representation")
    basket_preview = pd.DataFrame({"Transaction number": range(1, min(11,len(transactions)+1)),
                                   "Products": [", ".join(x) for x in transactions[:10]]})
    st.dataframe(basket_preview, width="stretch", hide_index=True)
    st.download_button("Download cleaned transaction data",
                       pd.DataFrame([(i+1,item) for i,b in enumerate(transactions) for item in b],
                                    columns=["TransactionID","Item"]).to_csv(index=False),
                       "cleaned_transactions.csv", "text/csv",
                       icon=":material/download:", width="stretch")

st.caption("Market basket analysis · Apriori · FP-Growth · Association rules · Product correlation")
