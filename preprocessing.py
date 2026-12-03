import pandas as pd

def prepare_transactions(df, transaction_col, item_col):
    data = df[[transaction_col, item_col]].copy()
    data = data.dropna(subset=[transaction_col, item_col])
    data[transaction_col] = data[transaction_col].astype(str).str.strip()
    data[item_col] = data[item_col].astype(str).str.strip()
    data = data[(data[transaction_col] != "") & (data[item_col] != "")]
    data[item_col] = data[item_col].str.lower().str.title()
    return data.groupby(transaction_col)[item_col].apply(lambda x: sorted(set(x))).tolist()
