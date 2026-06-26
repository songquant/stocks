import sys, baostock as bs, pandas as pd
from datetime import datetime
import time

print("=" * 60)
print("BaoStock 历史成分股查询测试")
print("=" * 60)

lg = bs.login()
print(f"Login: code={lg.error_code}, msg={lg.error_msg}")

test_dates = ["2010-01-01", "2015-01-05", "2019-01-02", "2020-01-02", "2024-01-02"]

for date in test_dates:
    print(f"\n--- 查询日期: {date} ---")
    rs = bs.query_hs300_stocks(date=date)
    if rs.error_code != '0':
        print(f"  Error: {rs.error_msg}")
        continue
    
    data_list = []
    while rs.next():
        data_list.append(rs.get_row_data())
    
    df = pd.DataFrame(data_list, columns=rs.fields)
    print(f"  成分股数量: {len(df)}")
    if len(df) > 0:
        print(f"  列名: {list(df.columns)}")
        print(f"  前5只: {df['code'].head().tolist()}")
    time.sleep(0.5)

bs.logout()
print("\n测试完成")
