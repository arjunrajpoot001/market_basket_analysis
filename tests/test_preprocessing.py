import pandas as pd
from preprocessing import prepare_transactions

def test_prepare_transactions_removes_duplicates_and_normalizes():
    df = pd.DataFrame({"tid":["1","1","1","2",None],
                       "item":[" milk ","Milk","bread","eggs","tea"]})
    assert prepare_transactions(df,"tid","item") == [["Bread","Milk"],["Eggs"]]
