import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

n_users = 1000
start_date = datetime(2023, 1, 1)
end_date = datetime(2024, 4, 20)
total_days = (end_date - start_date).days

user_segments = np.random.choice(['high', 'medium', 'low'], 
                                   size=n_users, 
                                   p=[0.15, 0.35, 0.5])

order_data = []

for user_id in range(1, n_users + 1):
    segment = user_segments[user_id - 1]
    
    if segment == 'high':
        n_orders = np.random.randint(10, 50)
        avg_order_value = np.random.uniform(500, 2000)
        cost_ratio = np.random.uniform(0.3, 0.5)
        last_purchase_days = np.random.randint(0, 90)
    elif segment == 'medium':
        n_orders = np.random.randint(3, 15)
        avg_order_value = np.random.uniform(150, 500)
        cost_ratio = np.random.uniform(0.4, 0.6)
        last_purchase_days = np.random.randint(30, 180)
    else:
        n_orders = np.random.randint(1, 5)
        avg_order_value = np.random.uniform(50, 150)
        cost_ratio = np.random.uniform(0.5, 0.7)
        last_purchase_days = np.random.randint(90, 365)
    
    last_purchase_date = end_date - timedelta(days=last_purchase_days)
    
    for order_num in range(n_orders):
        if order_num == n_orders - 1:
            order_date = last_purchase_date
        else:
            days_from_start = np.random.randint(0, (last_purchase_date - start_date).days + 1)
            order_date = start_date + timedelta(days=days_from_start)
        
        order_amount = np.random.normal(avg_order_value, avg_order_value * 0.2)
        order_amount = max(50, order_amount)
        
        cost = order_amount * cost_ratio
        
        order_data.append({
            'user_id': user_id,
            'order_date': order_date.strftime('%Y-%m-%d'),
            'order_amount': round(order_amount, 2),
            'cost': round(cost, 2)
        })

orders_df = pd.DataFrame(order_data)
orders_df['order_date'] = pd.to_datetime(orders_df['order_date'])

orders_df = orders_df.sort_values(['user_id', 'order_date'])

min_date = orders_df['order_date'].min()
max_date = orders_df['order_date'].max()

orders_df.to_csv('orders_data.csv', index=False, encoding='utf-8')

print(f"成功生成订单数据！")
print(f"用户数: {n_users}")
print(f"订单数: {len(orders_df)}")
print(f"日期范围: {min_date.strftime('%Y-%m-%d')} 至 {max_date.strftime('%Y-%m-%d')}")
print(f"数据已保存到: orders_data.csv")
print(f"\n数据预览:")
print(orders_df.head())
print(f"\n按用户分段统计:")
print(f"高价值用户数: {sum(user_segments == 'high')}")
print(f"中价值用户数: {sum(user_segments == 'medium')}")
print(f"低价值用户数: {sum(user_segments == 'low')}")
