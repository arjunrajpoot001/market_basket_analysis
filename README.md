# Market Basket Analysis Using Apriori and FP-Growth

An interactive Streamlit application for grocery transaction analysis.

## Features
- CSV upload with configurable transaction-ID and product columns
- Data cleaning and conversion to transaction baskets
- Frequent itemset mining with Apriori and FP-Growth
- Association rules evaluated using support, confidence and lift
- Product-presence correlation (Pearson/phi coefficient) heatmap
- Constraint-based rule filtering by selected products and rule side
- Runtime and frequent-itemset comparison
- CSV downloads for rules and cleaned transactions
- Submit-driven analysis controls and interactive result ranking

## Requirements
- Python 3.10 or newer

## Installation
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (normally http://localhost:8501).

On Windows, double-click `run_app.bat` to check/install the required packages and start the app.

## Dataset format
The default format is a long/tidy CSV with one product per row:

| TransactionID | Item |
|---|---|
| T001 | Milk |
| T001 | Bread |
| T002 | Bread |

The app loads its demonstration dataset from `data/Groceries_dataset.csv`. It combines `Member_number` and `Date` to form a basket ID and uses `itemDescription` as the product column. Upload your own CSV and map the transaction ID and product columns in the sidebar to analyze another dataset.

## Metric definitions
- Support(A -> B) = transactions containing A and B / all transactions
- Confidence(A -> B) = Support(A and B) / Support(A)
- Lift(A -> B) = Confidence(A -> B) / Support(B)

Lift > 1 indicates positive association relative to independence; lift = 1 indicates independence; lift < 1 indicates negative association. Association is not proof of causation.

## Notes on benchmarking
Apriori and FP-Growth are both run on the same basket matrix and minimum-support threshold. Runtime varies with dataset size, hardware and threshold. For formal evaluation, run multiple trials and report the mean/median runtime on the same dataset and environment.

Check the source dataset's terms before redistributing it.
