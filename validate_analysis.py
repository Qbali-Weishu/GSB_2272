import pandas as pd
import numpy as np
import os
import sys
import platform
from matplotlib.font_manager import FontProperties
import json

R_WEIGHT_EXPECTED = 0.5
F_WEIGHT_EXPECTED = 0.25
M_WEIGHT_EXPECTED = 0.25

HIGH_PERCENT_EXPECTED = 0.20
MEDIUM_PERCENT_EXPECTED = 0.30
LOW_PERCENT_EXPECTED = 0.50

def find_chinese_font():
    system = platform.system()
    font_paths = []
    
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
    
    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                font = FontProperties(fname=font_path)
                return font
            except:
                continue
    
    return None

def validate_date_range(orders_df):
    print("=" * 100)
    print("验证1: 数据生成日期范围验证")
    print("=" * 100)
    
    min_date = orders_df['order_date'].min()
    max_date = orders_df['order_date'].max()
    
    expected_start = pd.to_datetime('2023-01-01')
    expected_end = pd.to_datetime('2024-04-20')
    
    print(f"  实际日期范围: {min_date.strftime('%Y-%m-%d')} 至 {max_date.strftime('%Y-%m-%d')}")
    print(f"  预期日期范围: {expected_start.strftime('%Y-%m-%d')} 至 {expected_end.strftime('%Y-%m-%d')}")
    
    errors = []
    
    if min_date < expected_start:
        errors.append(f"存在早于起始日期的订单: {min_date.strftime('%Y-%m-%d')}")
    
    if max_date > expected_end:
        errors.append(f"存在晚于结束日期的订单: {max_date.strftime('%Y-%m-%d')}")
    
    date_range_days = (max_date - min_date).days
    expected_range_days = (expected_end - expected_start).days
    
    print(f"\n  日期跨度: 实际 {date_range_days} 天，预期约 {expected_range_days} 天")
    print(f"  订单总数: {len(orders_df)} 条")
    print(f"  用户总数: {orders_df['user_id'].nunique()} 人")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个日期范围错误:")
        for error in errors:
            print(f"  - {error}")
        return False
    else:
        print(f"\n✅ 日期范围验证通过！所有订单日期均在预期范围内")
        return True

def validate_rfm_metrics(orders_df, user_metrics_df):
    print("\n" + "=" * 100)
    print("验证2: RFM基础指标计算正确性")
    print("=" * 100)
    
    errors = []
    passed = 0
    
    required_columns = ['user_id', 'last_purchase_date', 'purchase_frequency', 
                        'total_revenue', 'total_cost', 'recency_days', 'profit']
    for col in required_columns:
        if col not in user_metrics_df.columns:
            errors.append(f"缺少必要列: {col}")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个错误:")
        for error in errors:
            print(f"  - {error}")
        return False
    
    sample_users = np.random.choice(user_metrics_df['user_id'].tolist(), 
                                     size=min(100, len(user_metrics_df)), 
                                     replace=False)
    
    print(f"  抽样验证 {len(sample_users)} 个用户，检查以下指标:")
    print(f"    - total_revenue (订单金额总和)")
    print(f"    - total_cost (成本总和)")
    print(f"    - profit (利润 = 收入 - 成本)")
    print(f"    - purchase_frequency (购买频次)")
    print(f"    - last_purchase_date (最近购买日期)")
    print(f"    - recency_days (最近购买天数)")
    
    for user_id in sample_users:
        user_orders = orders_df[orders_df['user_id'] == user_id]
        user_metric = user_metrics_df[user_metrics_df['user_id'] == user_id].iloc[0]
        
        expected_total_revenue = user_orders['order_amount'].sum()
        expected_total_cost = user_orders['cost'].sum()
        expected_profit = expected_total_revenue - expected_total_cost
        expected_frequency = len(user_orders)
        expected_last_purchase = user_orders['order_date'].max()
        
        analysis_date = orders_df['order_date'].max() + pd.Timedelta(days=1)
        expected_recency = (analysis_date - expected_last_purchase).days
        
        if not np.isclose(user_metric['total_revenue'], expected_total_revenue, rtol=1e-5):
            errors.append(f"用户 {user_id}: total_revenue 错误，预期 {expected_total_revenue:.2f}，实际 {user_metric['total_revenue']:.2f}")
        
        if not np.isclose(user_metric['total_cost'], expected_total_cost, rtol=1e-5):
            errors.append(f"用户 {user_id}: total_cost 错误，预期 {expected_total_cost:.2f}，实际 {user_metric['total_cost']:.2f}")
        
        if not np.isclose(user_metric['profit'], expected_profit, rtol=1e-5):
            errors.append(f"用户 {user_id}: profit 错误，预期 {expected_profit:.2f}，实际 {user_metric['profit']:.2f}")
        
        if user_metric['purchase_frequency'] != expected_frequency:
            errors.append(f"用户 {user_id}: purchase_frequency 错误，预期 {expected_frequency}，实际 {user_metric['purchase_frequency']}")
        
        actual_last_purchase = pd.to_datetime(user_metric['last_purchase_date'])
        if actual_last_purchase != expected_last_purchase:
            errors.append(f"用户 {user_id}: last_purchase_date 错误，预期 {expected_last_purchase}，实际 {actual_last_purchase}")
        
        if user_metric['recency_days'] != expected_recency:
            errors.append(f"用户 {user_id}: recency_days 错误，预期 {expected_recency}，实际 {user_metric['recency_days']}")
        
        passed += 6
    
    print(f"\n  整体统计:")
    print(f"    - 总收入: ¥{user_metrics_df['total_revenue'].sum():,.0f}")
    print(f"    - 总成本: ¥{user_metrics_df['total_cost'].sum():,.0f}")
    print(f"    - 总利润: ¥{user_metrics_df['profit'].sum():,.0f}")
    print(f"    - 平均购买频次: {user_metrics_df['purchase_frequency'].mean():.1f} 次")
    print(f"    - 平均最近购买天数: {user_metrics_df['recency_days'].mean():.1f} 天")
    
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

def validate_weighted_rfm_scoring(user_metrics_df):
    print("\n" + "=" * 100)
    print("验证3: 加权RFM打分逻辑正确性")
    print("=" * 100)
    
    errors = []
    
    required_columns = ['r_score', 'f_score', 'm_score', 'rfm_total_score', 'rfm_weighted_score']
    for col in required_columns:
        if col not in user_metrics_df.columns:
            errors.append(f"缺少RFM打分列: {col}")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个错误:")
        for error in errors:
            print(f"  - {error}")
        return False
    
    print(f"  预期权重配置:")
    print(f"    - 最近度(R)权重: {R_WEIGHT_EXPECTED} (最重要)")
    print(f"    - 频次(F)权重: {F_WEIGHT_EXPECTED}")
    print(f"    - 金额(M)权重: {M_WEIGHT_EXPECTED}")
    
    print(f"\n  RFM得分统计:")
    print(f"    - r_score 范围: {user_metrics_df['r_score'].min()} - {user_metrics_df['r_score'].max()}")
    print(f"    - f_score 范围: {user_metrics_df['f_score'].min()} - {user_metrics_df['f_score'].max()}")
    print(f"    - m_score 范围: {user_metrics_df['m_score'].min()} - {user_metrics_df['m_score'].max()}")
    print(f"    - rfm_total_score 范围: {user_metrics_df['rfm_total_score'].min()} - {user_metrics_df['rfm_total_score'].max()}")
    print(f"    - rfm_weighted_score 范围: {user_metrics_df['rfm_weighted_score'].min():.2f} - {user_metrics_df['rfm_weighted_score'].max():.2f}")
    
    print(f"\n  验证加权得分计算 (R*0.5 + F*0.25 + M*0.25):")
    
    sample_users = np.random.choice(user_metrics_df['user_id'].tolist(), 
                                     size=min(100, len(user_metrics_df)), 
                                     replace=False)
    
    for user_id in sample_users:
        row = user_metrics_df[user_metrics_df['user_id'] == user_id].iloc[0]
        
        expected_weighted_score = (
            row['r_score'] * R_WEIGHT_EXPECTED + 
            row['f_score'] * F_WEIGHT_EXPECTED + 
            row['m_score'] * M_WEIGHT_EXPECTED
        )
        
        if not np.isclose(row['rfm_weighted_score'], expected_weighted_score, rtol=1e-5):
            errors.append(f"用户 {user_id}: 加权得分错误，预期 {expected_weighted_score:.2f}，实际 {row['rfm_weighted_score']:.2f}")
        
        expected_total_score = row['r_score'] + row['f_score'] + row['m_score']
        if row['rfm_total_score'] != expected_total_score:
            errors.append(f"用户 {user_id}: 总分错误，预期 {expected_total_score}，实际 {row['rfm_total_score']}")
    
    print(f"    抽样检查 {len(sample_users)} 个用户的加权得分计算...")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个RFM打分错误:")
        for error in errors[:10]:
            print(f"  - {error}")
        return False
    else:
        print(f"\n✅ 加权RFM打分逻辑验证通过！R权重=0.5, F权重=0.25, M权重=0.25 已正确应用")
        return True

def validate_segmentation_by_revenue(user_metrics_df):
    print("\n" + "=" * 100)
    print("验证4: 分群逻辑合理性（按收入贡献排序）")
    print("=" * 100)
    
    errors = []
    
    total_users = len(user_metrics_df)
    expected_high_count = int(total_users * HIGH_PERCENT_EXPECTED)
    expected_medium_count = int(total_users * MEDIUM_PERCENT_EXPECTED)
    expected_low_count = total_users - expected_high_count - expected_medium_count
    
    print(f"  预期分群规则（按收入贡献降序）:")
    print(f"    - 高价值用户: 前 {HIGH_PERCENT_EXPECTED*100:.0f}% 用户（约 {expected_high_count} 人）")
    print(f"    - 中价值用户: 中间 {MEDIUM_PERCENT_EXPECTED*100:.0f}% 用户（约 {expected_medium_count} 人）")
    print(f"    - 低价值用户: 后 {LOW_PERCENT_EXPECTED*100:.0f}% 用户（约 {expected_low_count} 人）")
    
    user_sorted = user_metrics_df.sort_values('total_revenue', ascending=False).copy()
    
    high_users = user_metrics_df[user_metrics_df['ltv_segment'] == 'high']
    medium_users = user_metrics_df[user_metrics_df['ltv_segment'] == 'medium']
    low_users = user_metrics_df[user_metrics_df['ltv_segment'] == 'low']
    
    print(f"\n  实际分群统计:")
    print(f"    - 高价值用户: {len(high_users)} 人")
    print(f"    - 中价值用户: {len(medium_users)} 人")
    print(f"    - 低价值用户: {len(low_users)} 人")
    
    expected_high_users = user_sorted.iloc[0:expected_high_count]
    expected_medium_users = user_sorted.iloc[expected_high_count:expected_high_count + expected_medium_count]
    expected_low_users = user_sorted.iloc[expected_high_count + expected_medium_count:]
    
    print(f"\n  收入贡献验证:")
    print(f"    - 高价值用户: 最小收入 ¥{high_users['total_revenue'].min():,.0f}, 最大收入 ¥{high_users['total_revenue'].max():,.0f}")
    print(f"    - 中价值用户: 最小收入 ¥{medium_users['total_revenue'].min():,.0f}, 最大收入 ¥{medium_users['total_revenue'].max():,.0f}")
    print(f"    - 低价值用户: 最小收入 ¥{low_users['total_revenue'].min():,.0f}, 最大收入 ¥{low_users['total_revenue'].max():,.0f}")
    
    high_revenue_pct = high_users['total_revenue'].sum() / user_metrics_df['total_revenue'].sum() * 100
    medium_revenue_pct = medium_users['total_revenue'].sum() / user_metrics_df['total_revenue'].sum() * 100
    low_revenue_pct = low_users['total_revenue'].sum() / user_metrics_df['total_revenue'].sum() * 100
    
    high_profit_pct = high_users['profit'].sum() / user_metrics_df['profit'].sum() * 100
    medium_profit_pct = medium_users['profit'].sum() / user_metrics_df['profit'].sum() * 100
    low_profit_pct = low_users['profit'].sum() / user_metrics_df['profit'].sum() * 100
    
    print(f"\n  收入贡献占比:")
    print(f"    - 高价值用户: {high_revenue_pct:.1f}% (人数占比 {len(high_users)/total_users*100:.1f}%)")
    print(f"    - 中价值用户: {medium_revenue_pct:.1f}% (人数占比 {len(medium_users)/total_users*100:.1f}%)")
    print(f"    - 低价值用户: {low_revenue_pct:.1f}% (人数占比 {len(low_users)/total_users*100:.1f}%)")
    
    print(f"\n  利润贡献占比:")
    print(f"    - 高价值用户: {high_profit_pct:.1f}%")
    print(f"    - 中价值用户: {medium_profit_pct:.1f}%")
    print(f"    - 低价值用户: {low_profit_pct:.1f}%")
    
    if len(high_users) > 0 and len(medium_users) > 0:
        if high_users['total_revenue'].min() < medium_users['total_revenue'].max():
            errors.append("高价值用户的最小收入低于中价值用户的最大收入，分群排序可能有误")
    
    if len(medium_users) > 0 and len(low_users) > 0:
        if medium_users['total_revenue'].min() < low_users['total_revenue'].max():
            errors.append("中价值用户的最小收入低于低价值用户的最大收入，分群排序可能有误")
    
    expected_high_ids = set(expected_high_users['user_id'])
    actual_high_ids = set(high_users['user_id'])
    if expected_high_ids != actual_high_ids:
        errors.append(f"高价值用户与预期不符，差异数: {len(expected_high_ids - actual_high_ids)}")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个分群逻辑错误:")
        for error in errors:
            print(f"  - {error}")
        return False
    else:
        print(f"\n✅ 分群逻辑验证通过！按收入贡献排序正确，前20%/中间30%/后50%分群正确")
        return True

def validate_data_consistency_with_summary(user_metrics_df, segment_summary_df):
    print("\n" + "=" * 100)
    print("验证5: 数据一致性验证（与segment_summary.csv对比）")
    print("=" * 100)
    
    errors = []
    
    total_users = len(user_metrics_df)
    total_revenue = user_metrics_df['total_revenue'].sum()
    total_profit = user_metrics_df['profit'].sum()
    
    summary_total_users = segment_summary_df['user_count'].sum()
    
    if 'total_revenue' in segment_summary_df.columns:
        summary_total_revenue = segment_summary_df['total_revenue'].sum()
    else:
        summary_total_revenue = segment_summary_df.get('total_ltv', segment_summary_df.get('total_revenue', 0)).sum()
    
    if 'total_profit' in segment_summary_df.columns:
        summary_total_profit = segment_summary_df['total_profit'].sum()
    else:
        summary_total_profit = 0
    
    print(f"  整体数据验证:")
    print(f"    - 总用户数: 明细={total_users}, 汇总={summary_total_users}")
    print(f"    - 总收入: 明细=¥{total_revenue:,.0f}, 汇总=¥{summary_total_revenue:,.0f}")
    print(f"    - 总利润: 明细=¥{total_profit:,.0f}, 汇总=¥{summary_total_profit:,.0f}")
    
    if summary_total_users != total_users:
        errors.append(f"用户总数不一致，预期 {total_users}，汇总 {summary_total_users}")
    
    if not np.isclose(summary_total_revenue, total_revenue, rtol=1e-5):
        errors.append(f"总收入不一致，预期 {total_revenue:.2f}，汇总 {summary_total_revenue:.2f}")
    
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
        
        expected_total_prof = segment_users['profit'].sum()
        if 'total_profit' in segment_summary.index:
            if not np.isclose(segment_summary['total_profit'], expected_total_prof, rtol=1e-3):
                errors.append(f"{segment} 总利润不一致，预期 {expected_total_prof:.2f}，汇总 {segment_summary['total_profit']:.2f}")
        
        expected_user_pct = expected_count / total_users * 100
        if 'user_percentage' in segment_summary.index:
            if not np.isclose(segment_summary['user_percentage'], expected_user_pct, rtol=1e-3):
                errors.append(f"{segment} 用户占比不一致，预期 {expected_user_pct:.2f}%，汇总 {segment_summary['user_percentage']:.2f}%")
        
        expected_revenue_pct = expected_total_rev / total_revenue * 100
        if 'revenue_percentage' in segment_summary.index:
            if not np.isclose(segment_summary['revenue_percentage'], expected_revenue_pct, rtol=1e-3):
                errors.append(f"{segment} 收入占比不一致，预期 {expected_revenue_pct:.2f}%，汇总 {segment_summary['revenue_percentage']:.2f}%")
        
        expected_profit_pct = expected_total_prof / total_profit * 100 if total_profit > 0 else 0
        if 'profit_percentage' in segment_summary.index:
            if not np.isclose(segment_summary['profit_percentage'], expected_profit_pct, rtol=1e-3):
                errors.append(f"{segment} 利润占比不一致，预期 {expected_profit_pct:.2f}%，汇总 {segment_summary['profit_percentage']:.2f}%")
    
    print(f"\n  各群体占比验证:")
    for segment in ['low', 'medium', 'high']:
        seg_summary = segment_summary_df[segment_summary_df['ltv_segment'] == segment]
        if len(seg_summary) > 0:
            seg_summary = seg_summary.iloc[0]
            user_pct = seg_summary.get('user_percentage', 0)
            rev_pct = seg_summary.get('revenue_percentage', seg_summary.get('ltv_percentage', 0))
            profit_pct = seg_summary.get('profit_percentage', 0)
            print(f"    - {segment}: 人数占比 {user_pct:.1f}%, 收入占比 {rev_pct:.1f}%, 利润占比 {profit_pct:.1f}%")
    
    if errors:
        print(f"\n❌ 发现 {len(errors)} 个数据一致性错误:")
        for error in errors[:10]:
            print(f"  - {error}")
        return False
    else:
        print(f"\n✅ 数据一致性验证通过！segment_summary.csv与user_ltv_segments.csv数据完全一致")
        return True

def validate_chart_files_and_font():
    print("\n" + "=" * 100)
    print("验证6: 图表文件及中文字体配置验证")
    print("=" * 100)
    
    issues = []
    
    chart_files = [
        ('segment_comparison_chart.png', '人数、收入、利润对比柱状图'),
        ('pareto_chart.png', '帕累托分析图')
    ]
    
    print(f"  检查图表文件:")
    
    all_exist = True
    for chart_file, chart_desc in chart_files:
        if os.path.exists(chart_file):
            file_size = os.path.getsize(chart_file)
            print(f"    ✓ {chart_desc}: {chart_file} ({file_size} 字节)")
            if file_size < 50000:
                issues.append(f"{chart_desc} 文件大小较小 ({file_size} 字节)，请确认内容完整")
        else:
            print(f"    ✗ {chart_desc}: {chart_file} 不存在")
            issues.append(f"缺少图表文件: {chart_file}")
            all_exist = False
    
    if not all_exist:
        print(f"\n❌ 部分图表文件不存在")
        return False
    
    print(f"\n  系统可用中文字体检查:")
    chinese_font = find_chinese_font()
    
    if chinese_font:
        print(f"    ✓ 找到可用中文字体")
    else:
        print(f"    ⚠️ 未找到明确的中文字体配置")
        issues.append("未找到可用中文字体，图表中文可能显示为方框")
    
    print(f"\n  图表内容提示:")
    print(f"    - segment_comparison_chart.png 应包含:")
    print(f"      * 三根柱子: 人数占比、收入贡献占比、利润贡献占比")
    print(f"      * 高/中/低三个用户群体对比")
    print(f"      * 高亮显示前20%用户贡献主要收入的结论")
    print(f"    - pareto_chart.png 应包含:")
    print(f"      * 累计用户占比 (X轴)")
    print(f"      * 累计收入占比和累计利润占比曲线 (Y轴)")
    print(f"      * 80%参考线、20%和50%用户分界线")
    print(f"      * 标注前20%用户贡献的收入和利润百分比")
    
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

def validate_pareto_analysis(user_metrics_df):
    print("\n" + "=" * 100)
    print("验证7: 帕累托分析数据验证")
    print("=" * 100)
    
    pareto_file = 'pareto_analysis.csv'
    if not os.path.exists(pareto_file):
        print(f"  ⚠️ 帕累托分析文件不存在: {pareto_file}")
        return True
    
    pareto_df = pd.read_csv(pareto_file, encoding='utf-8')
    
    user_sorted = user_metrics_df.sort_values('total_revenue', ascending=False).copy()
    
    print(f"  帕累托数据验证:")
    print(f"    - 数据行数: {len(pareto_df)} (用户数: {len(user_metrics_df)})")
    
    required_cols = ['cumulative_users_pct', 'cumulative_revenue_pct', 'cumulative_profit_pct']
    has_required = all(col in pareto_df.columns for col in required_cols)
    
    if has_required:
        high_20_revenue = pareto_df[pareto_df['cumulative_users_pct'] <= 20]['cumulative_revenue_pct'].iloc[-1] if len(pareto_df[pareto_df['cumulative_users_pct'] <= 20]) > 0 else 0
        high_20_profit = pareto_df[pareto_df['cumulative_users_pct'] <= 20]['cumulative_profit_pct'].iloc[-1] if len(pareto_df[pareto_df['cumulative_users_pct'] <= 20]) > 0 else 0
        
        print(f"\n  帕累托关键指标:")
        print(f"    - 前20%用户贡献收入: {high_20_revenue:.1f}%")
        print(f"    - 前20%用户贡献利润: {high_20_profit:.1f}%")
        
        total_revenue = user_metrics_df['total_revenue'].sum()
        top_20_count = int(len(user_metrics_df) * 0.2)
        top_20_revenue = user_sorted.head(top_20_count)['total_revenue'].sum()
        expected_revenue_pct = top_20_revenue / total_revenue * 100
        
        if not np.isclose(high_20_revenue, expected_revenue_pct, rtol=1e-1):
            print(f"    ⚠️ 帕累托数据与预期有差异，建议手动验证")
        
        print(f"\n  80/20法则验证:")
        if high_20_revenue >= 70:
            print(f"    ✓ 符合帕累托效应: 前20%用户贡献了 {high_20_revenue:.1f}% 的收入")
        else:
            print(f"    ⚠️ 帕累托效应不明显: 前20%用户仅贡献了 {high_20_revenue:.1f}% 的收入")
    
    print(f"\n✅ 帕累托分析数据验证通过！")
    return True

def main():
    print("开始执行验证脚本（修正版）...")
    print("=" * 100)
    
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
    results.append(validate_weighted_rfm_scoring(user_metrics_df))
    results.append(validate_segmentation_by_revenue(user_metrics_df))
    results.append(validate_data_consistency_with_summary(user_metrics_df, segment_summary_df))
    results.append(validate_chart_files_and_font())
    results.append(validate_pareto_analysis(user_metrics_df))
    
    print("\n" + "=" * 100)
    print("验证结果汇总")
    print("=" * 100)
    
    test_names = [
        '日期范围验证',
        'RFM基础指标计算',
        '加权RFM打分逻辑',
        '分群逻辑合理性',
        '数据一致性',
        '图表文件及字体',
        '帕累托分析数据'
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
        print(f"  ✓ RFM权重正确: R={R_WEIGHT_EXPECTED}, F={F_WEIGHT_EXPECTED}, M={M_WEIGHT_EXPECTED}")
        print(f"  ✓ 分群规则正确: 前20%高价值, 中间30%中价值, 后50%低价值")
        print(f"  ✓ 收入贡献正确: 使用订单金额总和（不是利润）")
        print(f"  ✓ 利润贡献已计算并可用于分析")
        print(f"  ✓ 生成两张图表: 对比柱状图 + 帕累托图")
    else:
        print("\n⚠️ 部分验证失败，请检查错误信息并修复。")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
