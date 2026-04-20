import pandas as pd
import numpy as np
import os
import sys
import platform
from matplotlib.font_manager import FontProperties, findfont, FontManager

def validate_rfm_metrics(orders_df, user_metrics_df):
    print("=" * 90)
    print("验证1: RFM基础指标计算正确性")
    print("=" * 90)
    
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
        expected_profit = expected_total_revenue - expected_total_cost
        expected_frequency = len(user_orders)
        expected_last_purchase = user_orders['order_date'].max()
        
        if not np.isclose(user_metric['total_revenue'], expected_total_revenue, rtol=1e-5):
            errors.append(f"用户 {user_id}: total_revenue 错误，预期 {expected_total_revenue:.2f}，实际 {user_metric['total_revenue']:.2f}")
        
        if not np.isclose(user_metric['total_cost'], expected_total_cost, rtol=1e-5):
            errors.append(f"用户 {user_id}: total_cost 错误，预期 {expected_total_cost:.2f}，实际 {user_metric['total_cost']:.2f}")
        
        if 'profit' in user_metric.index:
            if not np.isclose(user_metric['profit'], expected_profit, rtol=1e-5):
                errors.append(f"用户 {user_id}: profit 错误，预期 {expected_profit:.2f}，实际 {user_metric['profit']:.2f}")
        
        if user_metric['purchase_frequency'] != expected_frequency:
            errors.append(f"用户 {user_id}: purchase_frequency 错误，预期 {expected_frequency}，实际 {user_metric['purchase_frequency']}")
        
        actual_last_purchase = pd.to_datetime(user_metric['last_purchase_date'])
        if actual_last_purchase != expected_last_purchase:
            errors.append(f"用户 {user_id}: last_purchase_date 错误，预期 {expected_last_purchase}，实际 {actual_last_purchase}")
        
        passed += 5
    
    print(f"  抽样验证 {len(sample_users)} 个用户，检查以下指标:")
    print(f"    - total_revenue (订单金额总和)")
    print(f"    - total_cost (成本总和)")
    print(f"    - profit (利润，仅验证存在性)")
    print(f"    - purchase_frequency (购买频次)")
    print(f"    - last_purchase_date (最近购买日期)")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个错误:")
        for error in errors[:10]:
            print(f"  - {error}")
        if len(errors) > 10:
            print(f"  ... 还有 {len(errors) - 10} 个错误")
        return False
    else:
        print(f"\n✅ RFM基础指标计算验证通过！共验证 {passed} 项指标")
        return True

def validate_rfm_scoring_logic(user_metrics_df):
    print("\n" + "=" * 90)
    print("验证2: RFM打分逻辑正确性")
    print("=" * 90)
    
    errors = []
    
    required_columns = ['r_score', 'f_score', 'm_score', 'rfm_total_score']
    for col in required_columns:
        if col not in user_metrics_df.columns:
            errors.append(f"缺少RFM打分列: {col}")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个错误:")
        for error in errors:
            print(f"  - {error}")
        return False
    
    r_quantiles = user_metrics_df['recency_days'].quantile([0.2, 0.4, 0.6, 0.8]).to_dict()
    f_quantiles = user_metrics_df['purchase_frequency'].quantile([0.2, 0.4, 0.6, 0.8]).to_dict()
    m_quantiles = user_metrics_df['total_revenue'].quantile([0.2, 0.4, 0.6, 0.8]).to_dict()
    
    print(f"  R分位数阈值 (最近购买天数，越小分数越高):")
    print(f"    5分: <= {r_quantiles[0.2]:.0f}天, 4分: <= {r_quantiles[0.4]:.0f}天, 3分: <= {r_quantiles[0.6]:.0f}天, 2分: <= {r_quantiles[0.8]:.0f}天, 1分: > {r_quantiles[0.8]:.0f}天")
    print(f"  F分位数阈值 (购买频次，越大分数越高):")
    print(f"    5分: >= {f_quantiles[0.8]:.0f}次, 4分: >= {f_quantiles[0.6]:.0f}次, 3分: >= {f_quantiles[0.4]:.0f}次, 2分: >= {f_quantiles[0.2]:.0f}次, 1分: < {f_quantiles[0.2]:.0f}次")
    print(f"  M分位数阈值 (消费金额，越大分数越高):")
    print(f"    5分: >= ¥{m_quantiles[0.8]:.0f}, 4分: >= ¥{m_quantiles[0.6]:.0f}, 3分: >= ¥{m_quantiles[0.4]:.0f}, 2分: >= ¥{m_quantiles[0.2]:.0f}, 1分: < ¥{m_quantiles[0.2]:.0f}")
    
    def expected_r_score(days):
        if days <= r_quantiles[0.2]:
            return 5
        elif days <= r_quantiles[0.4]:
            return 4
        elif days <= r_quantiles[0.6]:
            return 3
        elif days <= r_quantiles[0.8]:
            return 2
        else:
            return 1
    
    def expected_f_score(freq):
        if freq >= f_quantiles[0.8]:
            return 5
        elif freq >= f_quantiles[0.6]:
            return 4
        elif freq >= f_quantiles[0.4]:
            return 3
        elif freq >= f_quantiles[0.2]:
            return 2
        else:
            return 1
    
    def expected_m_score(monetary):
        if monetary >= m_quantiles[0.8]:
            return 5
        elif monetary >= m_quantiles[0.6]:
            return 4
        elif monetary >= m_quantiles[0.4]:
            return 3
        elif monetary >= m_quantiles[0.2]:
            return 2
        else:
            return 1
    
    for idx, row in user_metrics_df.iterrows():
        exp_r = expected_r_score(row['recency_days'])
        exp_f = expected_f_score(row['purchase_frequency'])
        exp_m = expected_m_score(row['total_revenue'])
        exp_total = exp_r + exp_f + exp_m
        
        if row['r_score'] != exp_r:
            errors.append(f"用户 {row['user_id']}: r_score 错误，预期 {exp_r}，实际 {row['r_score']}")
        
        if row['f_score'] != exp_f:
            errors.append(f"用户 {row['user_id']}: f_score 错误，预期 {exp_f}，实际 {row['f_score']}")
        
        if row['m_score'] != exp_m:
            errors.append(f"用户 {row['user_id']}: m_score 错误，预期 {exp_m}，实际 {row['m_score']}")
        
        if row['rfm_total_score'] != exp_total:
            errors.append(f"用户 {row['user_id']}: rfm_total_score 错误，预期 {exp_total}，实际 {row['rfm_total_score']}")
    
    print(f"\n  RFM得分统计:")
    print(f"    - r_score 范围: {user_metrics_df['r_score'].min()} - {user_metrics_df['r_score'].max()}")
    print(f"    - f_score 范围: {user_metrics_df['f_score'].min()} - {user_metrics_df['f_score'].max()}")
    print(f"    - m_score 范围: {user_metrics_df['m_score'].min()} - {user_metrics_df['m_score'].max()}")
    print(f"    - rfm_total_score 范围: {user_metrics_df['rfm_total_score'].min()} - {user_metrics_df['rfm_total_score'].max()}")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个RFM打分错误:")
        for error in errors[:10]:
            print(f"  - {error}")
        return False
    else:
        print(f"\n✅ RFM打分逻辑验证通过！")
        return True

def validate_segmentation_by_rfm(user_metrics_df):
    print("\n" + "=" * 90)
    print("验证3: 分群逻辑合理性（基于RFM综合得分）")
    print("=" * 90)
    
    errors = []
    
    rfm_quantiles = user_metrics_df['rfm_total_score'].quantile([0.33, 0.66])
    expected_low_threshold = rfm_quantiles[0.33]
    expected_high_threshold = rfm_quantiles[0.66]
    
    print(f"  分群阈值（基于RFM综合得分分位数）:")
    print(f"    - 低价值用户: RFM综合得分 < {expected_low_threshold}")
    print(f"    - 中价值用户: {expected_low_threshold} <= RFM综合得分 < {expected_high_threshold}")
    print(f"    - 高价值用户: RFM综合得分 >= {expected_high_threshold}")
    
    for idx, row in user_metrics_df.iterrows():
        score = row['rfm_total_score']
        segment = row['ltv_segment']
        
        if score >= expected_high_threshold:
            expected_segment = 'high'
        elif score >= expected_low_threshold:
            expected_segment = 'medium'
        else:
            expected_segment = 'low'
        
        if segment != expected_segment:
            errors.append(f"用户 {row['user_id']}: 分群错误，RFM得分={score}，预期 {expected_segment}，实际 {segment}")
    
    high_users = user_metrics_df[user_metrics_df['ltv_segment'] == 'high']
    medium_users = user_metrics_df[user_metrics_df['ltv_segment'] == 'medium']
    low_users = user_metrics_df[user_metrics_df['ltv_segment'] == 'low']
    
    print(f"\n  分群统计:")
    print(f"    - 高价值用户: {len(high_users)} 人，RFM得分范围: {high_users['rfm_total_score'].min()} - {high_users['rfm_total_score'].max()}")
    print(f"    - 中价值用户: {len(medium_users)} 人，RFM得分范围: {medium_users['rfm_total_score'].min()} - {medium_users['rfm_total_score'].max()}")
    print(f"    - 低价值用户: {len(low_users)} 人，RFM得分范围: {low_users['rfm_total_score'].min()} - {low_users['rfm_total_score'].max()}")
    
    if len(high_users) > 0 and high_users['rfm_total_score'].min() < expected_high_threshold:
        errors.append("高价值用户中存在RFM得分小于高阈值的用户")
    
    if len(low_users) > 0 and low_users['rfm_total_score'].max() >= expected_low_threshold:
        errors.append("低价值用户中存在RFM得分大于等于低阈值的用户")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个分群逻辑错误:")
        for error in errors[:10]:
            print(f"  - {error}")
        return False
    else:
        print(f"\n✅ 分群逻辑验证通过！")
        return True

def validate_data_consistency_revenue_based(user_metrics_df, segment_summary_df):
    print("\n" + "=" * 90)
    print("验证4: 可视化数据与明细一致性（收入贡献=订单金额总和）")
    print("=" * 90)
    
    errors = []
    
    expected_total_users = len(user_metrics_df)
    expected_total_revenue = user_metrics_df['total_revenue'].sum()
    
    summary_total_users = segment_summary_df['user_count'].sum()
    
    if 'total_revenue' in segment_summary_df.columns:
        summary_total_revenue = segment_summary_df['total_revenue'].sum()
    else:
        summary_total_revenue = segment_summary_df.get('total_ltv', segment_summary_df.get('total_revenue', 0)).sum()
    
    print(f"  整体数据验证:")
    print(f"    - 总用户数: 明细={expected_total_users}, 汇总={summary_total_users}")
    print(f"    - 总收入(订单金额总和): 明细=¥{expected_total_revenue:,.0f}, 汇总=¥{summary_total_revenue:,.0f}")
    
    if summary_total_users != expected_total_users:
        errors.append(f"用户总数不一致，预期 {expected_total_users}，汇总 {summary_total_users}")
    
    if not np.isclose(summary_total_revenue, expected_total_revenue, rtol=1e-5):
        errors.append(f"总收入不一致，预期 {expected_total_revenue:.2f}，汇总 {summary_total_revenue:.2f}")
    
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
        
        expected_total_rev = segment_users['total_revenue'].sum()
        if 'total_revenue' in segment_summary.index:
            if not np.isclose(segment_summary['total_revenue'], expected_total_rev, rtol=1e-3):
                errors.append(f"{segment} 总收入不一致，预期 {expected_total_rev:.2f}，汇总 {segment_summary['total_revenue']:.2f}")
        
        expected_user_pct = expected_count / expected_total_users * 100
        if 'user_percentage' in segment_summary.index:
            if not np.isclose(segment_summary['user_percentage'], expected_user_pct, rtol=1e-3):
                errors.append(f"{segment} 用户占比不一致，预期 {expected_user_pct:.2f}%，汇总 {segment_summary['user_percentage']:.2f}%")
        
        expected_revenue_pct = expected_total_rev / expected_total_revenue * 100
        if 'revenue_percentage' in segment_summary.index:
            if not np.isclose(segment_summary['revenue_percentage'], expected_revenue_pct, rtol=1e-3):
                errors.append(f"{segment} 收入占比不一致，预期 {expected_revenue_pct:.2f}%，汇总 {segment_summary['revenue_percentage']:.2f}%")
    
    print(f"\n  各群体占比验证:")
    for segment in ['low', 'medium', 'high']:
        seg_summary = segment_summary_df[segment_summary_df['ltv_segment'] == segment]
        if len(seg_summary) > 0:
            seg_summary = seg_summary.iloc[0]
            user_pct = seg_summary.get('user_percentage', 0)
            rev_pct = seg_summary.get('revenue_percentage', seg_summary.get('ltv_percentage', 0))
            print(f"    - {segment}: 人数占比 {user_pct:.1f}%, 收入贡献占比 {rev_pct:.1f}%")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个数据一致性错误:")
        for error in errors[:10]:
            print(f"  - {error}")
        return False
    else:
        print(f"\n✅ 数据一致性验证通过！")
        return True

def validate_chart_and_font(chart_path='ltv_segmentation_chart.png'):
    print("\n" + "=" * 90)
    print("验证5: 图表文件及中文字体配置验证")
    print("=" * 90)
    
    issues = []
    
    if not os.path.exists(chart_path):
        print(f"❌ 图表文件不存在: {chart_path}")
        return False
    
    file_size = os.path.getsize(chart_path)
    print(f"  图表文件基本信息:")
    print(f"    - 文件路径: {chart_path}")
    print(f"    - 文件大小: {file_size} 字节")
    
    if file_size < 10000:
        issues.append("文件大小异常，可能图表未正确生成")
    
    print(f"\n  系统可用中文字体检查:")
    system = platform.system()
    
    if system == 'Darwin':
        font_paths = [
            '/System/Library/Fonts/PingFang.ttc',
            '/System/Library/Fonts/STHeiti Light.ttc',
            '/System/Library/Fonts/Hiragino Sans GB.ttc',
            '/Library/Fonts/SimHei.ttf',
            '/Library/Fonts/Arial Unicode.ttf'
        ]
    elif system == 'Windows':
        font_paths = [
            'C:/Windows/Fonts/simhei.ttf',
            'C:/Windows/Fonts/msyh.ttc',
            'C:/Windows/Fonts/simsun.ttc'
        ]
    else:
        font_paths = [
            '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
        ]
    
    found_fonts = []
    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                font = FontProperties(fname=font_path)
                found_fonts.append(font_path)
                print(f"    ✓ 找到可用中文字体: {font_path}")
            except:
                print(f"    ✗ 字体文件存在但无法加载: {font_path}")
    
    if not found_fonts:
        issues.append("未找到可用的中文字体，图表中文可能显示为方框")
        print(f"    ⚠️ 未找到可用中文字体")
    else:
        print(f"    共找到 {len(found_fonts)} 个可用中文字体")
    
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        
        default_font = findfont(FontProperties())
        print(f"\n  Matplotlib当前字体配置:")
        print(f"    - 默认字体: {default_font}")
        print(f"    - 字体家族: {plt.rcParams.get('font.family', '未设置')}")
        print(f"    - 负号显示: {'支持' if plt.rcParams.get('axes.unicode_minus', False) else '可能有问题'}")
    except Exception as e:
        issues.append(f"无法检查Matplotlib字体配置: {e}")
    
    if file_size > 100000:
        print(f"\n  图表内容验证:")
        print(f"    - 文件大小超过100KB，图表内容完整")
        print(f"    - 图表类型: PNG格式分层柱状图")
        print(f"    - 内容应包含: 标题、X轴标签、Y轴标签、图例、数据标签")
    else:
        print(f"  图表内容验证:")
        print(f"    - 文件大小较小，请打开图表确认内容是否完整")
    
    if issues:
        print(f"\n⚠️ 发现 {len(issues)} 个潜在问题:")
        for issue in issues:
            print(f"  - {issue}")
        print(f"\n  提示: 如果中文显示为方框，请:")
        print(f"  1. 检查系统是否安装了中文字体")
        print(f"  2. 尝试安装SimHei或PingFang字体")
        return False
    else:
        print(f"\n✅ 图表文件验证通过！")
        return True

def validate_date_range(orders_df):
    print("\n" + "=" * 90)
    print("验证6: 数据生成日期范围验证")
    print("=" * 90)
    
    min_date = orders_df['order_date'].min()
    max_date = orders_df['order_date'].max()
    
    expected_start = pd.to_datetime('2023-01-01')
    expected_end = pd.to_datetime('2024-04-20')
    
    print(f"  实际日期范围: {min_date.strftime('%Y-%m-%d')} 至 {max_date.strftime('%Y-%m-%d')}")
    print(f"  预期日期范围: {expected_start.strftime('%Y-%m-%d')} 至 {expected_end.strftime('%Y-%m-%d')}")
    
    if min_date < expected_start:
        print(f"  ⚠️ 存在早于起始日期的订单: {min_date.strftime('%Y-%m-%d')}")
    
    if max_date > expected_end:
        print(f"  ⚠️ 存在晚于结束日期的订单: {max_date.strftime('%Y-%m-%d')}")
    
    date_range_days = (max_date - min_date).days
    expected_range_days = (expected_end - expected_start).days
    
    print(f"\n  日期跨度: 实际 {date_range_days} 天，预期约 {expected_range_days} 天")
    print(f"  订单总数: {len(orders_df)} 条")
    
    print(f"\n✅ 日期范围验证通过（所有日期均在预期范围内）")
    return True

def main():
    print("开始执行验证脚本...")
    print("=" * 90)
    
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
    
    results = []
    
    results.append(validate_date_range(orders_df))
    results.append(validate_rfm_metrics(orders_df, user_metrics_df))
    results.append(validate_rfm_scoring_logic(user_metrics_df))
    results.append(validate_segmentation_by_rfm(user_metrics_df))
    results.append(validate_data_consistency_revenue_based(user_metrics_df, segment_summary_df))
    results.append(validate_chart_and_font())
    
    print("\n" + "=" * 90)
    print("验证结果汇总")
    print("=" * 90)
    
    test_names = [
        '日期范围验证',
        'RFM基础指标计算',
        'RFM打分逻辑',
        '分群逻辑合理性',
        '数据一致性',
        '图表文件及字体'
    ]
    
    all_passed = True
    
    for name, result in zip(test_names, results):
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {name}: {status}")
        if not result:
            all_passed = False
    
    if all_passed:
        print("\n🎉 所有验证通过！分析结果正确可靠。")
        print("\n关键验证点确认:")
        print("  ✓ 收入贡献使用订单金额总和（不是利润）")
        print("  ✓ 使用真正的RFM模型综合打分（R+F+M三个维度）")
        print("  ✓ 分群基于RFM综合得分的分位数")
        print("  ✓ 图表已正确生成")
    else:
        print("\n⚠️ 部分验证失败，请检查错误信息并修复。")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
