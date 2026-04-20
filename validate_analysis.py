import pandas as pd
import numpy as np
import os
import sys

def validate_ltv_calculation(orders_df, user_metrics_df):
    print("=" * 80)
    print("验证1: LTV计算正确性")
    print("=" * 80)
    
    errors = []
    passed = 0
    
    sample_users = np.random.choice(user_metrics_df['user_id'].tolist(), 
                                     size=min(100, len(user_metrics_df)), 
                                     replace=False)
    
    for user_id in sample_users:
        user_orders = orders_df[orders_df['user_id'] == user_id]
        user_metric = user_metrics_df[user_metrics_df['user_id'] == user_id].iloc[0]
        
        expected_total_revenue = user_orders['order_amount'].sum()
        expected_total_cost = user_orders['cost'].sum()
        expected_ltv = expected_total_revenue - expected_total_cost
        expected_frequency = len(user_orders)
        expected_last_purchase = user_orders['order_date'].max()
        
        if not np.isclose(user_metric['total_revenue'], expected_total_revenue, rtol=1e-5):
            errors.append(f"用户 {user_id}: total_revenue 错误，预期 {expected_total_revenue:.2f}，实际 {user_metric['total_revenue']:.2f}")
        
        if not np.isclose(user_metric['total_cost'], expected_total_cost, rtol=1e-5):
            errors.append(f"用户 {user_id}: total_cost 错误，预期 {expected_total_cost:.2f}，实际 {user_metric['total_cost']:.2f}")
        
        if not np.isclose(user_metric['ltv'], expected_ltv, rtol=1e-5):
            errors.append(f"用户 {user_id}: LTV 错误，预期 {expected_ltv:.2f}，实际 {user_metric['ltv']:.2f}")
        
        if user_metric['purchase_frequency'] != expected_frequency:
            errors.append(f"用户 {user_id}: purchase_frequency 错误，预期 {expected_frequency}，实际 {user_metric['purchase_frequency']}")
        
        actual_last_purchase = pd.to_datetime(user_metric['last_purchase_date'])
        if actual_last_purchase != expected_last_purchase:
            errors.append(f"用户 {user_id}: last_purchase_date 错误，预期 {expected_last_purchase}，实际 {actual_last_purchase}")
        
        passed += 5
    
    if errors:
        print(f"❌ 发现 {len(errors)} 个错误:")
        for error in errors[:10]:
            print(f"  - {error}")
        if len(errors) > 10:
            print(f"  ... 还有 {len(errors) - 10} 个错误")
        return False
    else:
        print(f"✅ LTV计算验证通过！抽样检查了 {len(sample_users)} 个用户，共 {passed} 项指标")
        return True

def validate_segmentation_logic(user_metrics_df, low_threshold, high_threshold):
    print("\n" + "=" * 80)
    print("验证2: 分群逻辑合理性")
    print("=" * 80)
    
    errors = []
    
    ltv_quantiles = user_metrics_df['ltv'].quantile([0.33, 0.66])
    expected_low = ltv_quantiles[0.33]
    expected_high = ltv_quantiles[0.66]
    
    if not np.isclose(low_threshold, expected_low, rtol=1e-5):
        errors.append(f"低价值阈值错误，预期 {expected_low:.2f}，实际 {low_threshold:.2f}")
    
    if not np.isclose(high_threshold, expected_high, rtol=1e-5):
        errors.append(f"高价值阈值错误，预期 {expected_high:.2f}，实际 {high_threshold:.2f}")
    
    for idx, row in user_metrics_df.iterrows():
        ltv = row['ltv']
        segment = row['ltv_segment']
        
        if ltv >= high_threshold:
            expected_segment = 'high'
        elif ltv >= low_threshold:
            expected_segment = 'medium'
        else:
            expected_segment = 'low'
        
        if segment != expected_segment:
            errors.append(f"用户 {row['user_id']}: 分群错误，LTV={ltv:.2f}，预期 {expected_segment}，实际 {segment}")
    
    high_users = user_metrics_df[user_metrics_df['ltv_segment'] == 'high']
    medium_users = user_metrics_df[user_metrics_df['ltv_segment'] == 'medium']
    low_users = user_metrics_df[user_metrics_df['ltv_segment'] == 'low']
    
    print(f"分群统计:")
    print(f"  - 高价值用户: {len(high_users)} 人，最小LTV: {high_users['ltv'].min():.2f}")
    print(f"  - 中价值用户: {len(medium_users)} 人，LTV范围: {medium_users['ltv'].min():.2f} - {medium_users['ltv'].max():.2f}")
    print(f"  - 低价值用户: {len(low_users)} 人，最大LTV: {low_users['ltv'].max():.2f}")
    
    print(f"\n分位数阈值:")
    print(f"  - 33%分位数 (低/中分界): {low_threshold:.2f}")
    print(f"  - 66%分位数 (中/高分界): {high_threshold:.2f}")
    
    if len(high_users) > 0 and high_users['ltv'].min() < high_threshold:
        errors.append("高价值用户中存在LTV小于高阈值的用户")
    
    if len(low_users) > 0 and low_users['ltv'].max() >= low_threshold:
        errors.append("低价值用户中存在LTV大于等于低阈值的用户")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个分群逻辑错误:")
        for error in errors[:10]:
            print(f"  - {error}")
        return False
    else:
        print(f"\n✅ 分群逻辑验证通过！")
        return True

def validate_data_consistency(user_metrics_df, segment_summary_df):
    print("\n" + "=" * 80)
    print("验证3: 可视化数据与明细一致性")
    print("=" * 80)
    
    errors = []
    
    expected_total_users = len(user_metrics_df)
    expected_total_ltv = user_metrics_df['ltv'].sum()
    
    summary_total_users = segment_summary_df['user_count'].sum()
    summary_total_ltv = segment_summary_df['total_ltv'].sum()
    
    if summary_total_users != expected_total_users:
        errors.append(f"用户总数不一致，预期 {expected_total_users}，汇总 {summary_total_users}")
    
    if not np.isclose(summary_total_ltv, expected_total_ltv, rtol=1e-5):
        errors.append(f"LTV总数不一致，预期 {expected_total_ltv:.2f}，汇总 {summary_total_ltv:.2f}")
    
    for segment in ['low', 'medium', 'high']:
        segment_users = user_metrics_df[user_metrics_df['ltv_segment'] == segment]
        segment_summary = segment_summary_df[segment_summary_df['ltv_segment'] == segment]
        
        if len(segment_summary) == 0:
            if len(segment_users) > 0:
                errors.append(f"{segment} 用户在汇总表中缺失")
            continue
        
        segment_summary = segment_summary.iloc[0]
        
        expected_count = len(segment_users)
        if segment_summary['user_count'] != expected_count:
            errors.append(f"{segment} 用户数不一致，预期 {expected_count}，汇总 {segment_summary['user_count']}")
        
        expected_avg_ltv = segment_users['ltv'].mean()
        if not np.isclose(segment_summary['avg_ltv'], expected_avg_ltv, rtol=1e-3):
            errors.append(f"{segment} 平均LTV不一致，预期 {expected_avg_ltv:.2f}，汇总 {segment_summary['avg_ltv']:.2f}")
        
        expected_user_pct = expected_count / expected_total_users * 100
        if not np.isclose(segment_summary['user_percentage'], expected_user_pct, rtol=1e-3):
            errors.append(f"{segment} 用户占比不一致，预期 {expected_user_pct:.2f}%，汇总 {segment_summary['user_percentage']:.2f}%")
        
        expected_ltv_pct = segment_users['ltv'].sum() / expected_total_ltv * 100
        if not np.isclose(segment_summary['ltv_percentage'], expected_ltv_pct, rtol=1e-3):
            errors.append(f"{segment} LTV占比不一致，预期 {expected_ltv_pct:.2f}%，汇总 {segment_summary['ltv_percentage']:.2f}%")
    
    print(f"数据一致性检查:")
    print(f"  - 总用户数: {expected_total_users}")
    print(f"  - 总LTV: ¥{expected_total_ltv:.2f}")
    print(f"  - 汇总表总用户数: {summary_total_users}")
    print(f"  - 汇总表总LTV: ¥{summary_total_ltv:.2f}")
    
    print(f"\n各群体占比验证:")
    for segment in ['low', 'medium', 'high']:
        seg_summary = segment_summary_df[segment_summary_df['ltv_segment'] == segment]
        if len(seg_summary) > 0:
            seg_summary = seg_summary.iloc[0]
            print(f"  - {segment}: 人数占比 {seg_summary['user_percentage']:.1f}%, 收入占比 {seg_summary['ltv_percentage']:.1f}%")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个数据一致性错误:")
        for error in errors[:10]:
            print(f"  - {error}")
        return False
    else:
        print(f"\n✅ 数据一致性验证通过！")
        return True

def validate_chart_file(chart_path='ltv_segmentation_chart.png'):
    print("\n" + "=" * 80)
    print("验证4: 图表文件输出验证")
    print("=" * 80)
    
    if os.path.exists(chart_path):
        file_size = os.path.getsize(chart_path)
        print(f"✅ 图表文件已存在: {chart_path}")
        print(f"  - 文件大小: {file_size} 字节")
        if file_size > 10000:
            print(f"  - 文件大小正常，图表内容完整")
            return True
        else:
            print(f"  ⚠️ 文件大小异常，可能图表未正确生成")
            return False
    else:
        print(f"❌ 图表文件不存在: {chart_path}")
        return False

def main():
    print("开始执行验证脚本...")
    print("=" * 80)
    
    required_files = ['orders_data.csv', 'user_ltv_segments.csv', 'segment_summary.csv']
    for file in required_files:
        if not os.path.exists(file):
            print(f"错误: 缺少必要文件 {file}")
            print(f"请先运行 generate_data.py 和 ltv_analysis.py")
            sys.exit(1)
    
    orders_df = pd.read_csv('orders_data.csv', encoding='utf-8')
    orders_df['order_date'] = pd.to_datetime(orders_df['order_date'])
    
    user_metrics_df = pd.read_csv('user_ltv_segments.csv', encoding='utf-8')
    user_metrics_df['last_purchase_date'] = pd.to_datetime(user_metrics_df['last_purchase_date'])
    
    segment_summary_df = pd.read_csv('segment_summary.csv', encoding='utf-8')
    
    ltv_quantiles = user_metrics_df['ltv'].quantile([0.33, 0.66])
    low_threshold = ltv_quantiles[0.33]
    high_threshold = ltv_quantiles[0.66]
    
    results = []
    
    results.append(validate_ltv_calculation(orders_df, user_metrics_df))
    results.append(validate_segmentation_logic(user_metrics_df, low_threshold, high_threshold))
    results.append(validate_data_consistency(user_metrics_df, segment_summary_df))
    results.append(validate_chart_file())
    
    print("\n" + "=" * 80)
    print("验证结果汇总")
    print("=" * 80)
    
    test_names = ['LTV计算正确性', '分群逻辑合理性', '数据一致性', '图表文件输出']
    all_passed = True
    
    for name, result in zip(test_names, results):
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {name}: {status}")
        if not result:
            all_passed = False
    
    if all_passed:
        print("\n🎉 所有验证通过！分析结果正确可靠。")
    else:
        print("\n⚠️ 部分验证失败，请检查错误信息并修复。")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
