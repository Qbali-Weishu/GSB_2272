import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from matplotlib.font_manager import FontProperties
import os
import platform

R_WEIGHT = 0.5
F_WEIGHT = 0.25
M_WEIGHT = 0.25

HIGH_VALUE_PERCENT = 0.20
MEDIUM_VALUE_PERCENT = 0.30
LOW_VALUE_PERCENT = 0.50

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

def load_data(file_path='orders_data.csv'):
    df = pd.read_csv(file_path, encoding='utf-8')
    df['order_date'] = pd.to_datetime(df['order_date'])
    return df

def calculate_rfm_metrics(df):
    analysis_date = df['order_date'].max() + pd.Timedelta(days=1)
    
    user_metrics = df.groupby('user_id').agg(
        last_purchase_date=('order_date', 'max'),
        purchase_frequency=('order_date', 'count'),
        total_revenue=('order_amount', 'sum'),
        total_cost=('cost', 'sum')
    ).reset_index()
    
    user_metrics['recency_days'] = (analysis_date - user_metrics['last_purchase_date']).dt.days
    user_metrics['profit'] = user_metrics['total_revenue'] - user_metrics['total_cost']
    
    return user_metrics

def calculate_weighted_rfm_scores(user_metrics):
    r_quantiles = user_metrics['recency_days'].quantile([0.2, 0.4, 0.6, 0.8]).to_dict()
    f_quantiles = user_metrics['purchase_frequency'].quantile([0.2, 0.4, 0.6, 0.8]).to_dict()
    m_quantiles = user_metrics['total_revenue'].quantile([0.2, 0.4, 0.6, 0.8]).to_dict()
    
    def get_r_score(days):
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
    
    def get_f_score(freq):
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
    
    def get_m_score(monetary):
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
    
    user_metrics['r_score'] = user_metrics['recency_days'].apply(get_r_score)
    user_metrics['f_score'] = user_metrics['purchase_frequency'].apply(get_f_score)
    user_metrics['m_score'] = user_metrics['total_revenue'].apply(get_m_score)
    
    user_metrics['rfm_weighted_score'] = (
        user_metrics['r_score'] * R_WEIGHT + 
        user_metrics['f_score'] * F_WEIGHT + 
        user_metrics['m_score'] * M_WEIGHT
    )
    
    user_metrics['rfm_total_score'] = user_metrics['r_score'] + user_metrics['f_score'] + user_metrics['m_score']
    
    return user_metrics, r_quantiles, f_quantiles, m_quantiles

def segment_users_by_revenue_contribution(user_metrics):
    user_sorted = user_metrics.sort_values('total_revenue', ascending=False).copy()
    
    total_users = len(user_sorted)
    
    high_cutoff = int(total_users * HIGH_VALUE_PERCENT)
    medium_cutoff = high_cutoff + int(total_users * MEDIUM_VALUE_PERCENT)
    
    user_sorted['ltv_segment'] = 'low'
    user_sorted.loc[user_sorted.index[0:high_cutoff], 'ltv_segment'] = 'high'
    user_sorted.loc[user_sorted.index[high_cutoff:medium_cutoff], 'ltv_segment'] = 'medium'
    
    user_metrics = user_sorted.sort_index()
    
    return user_metrics

def calculate_pareto_data(user_metrics):
    user_sorted = user_metrics.sort_values('total_revenue', ascending=False).copy()
    
    user_sorted['cumulative_users'] = range(1, len(user_sorted) + 1)
    user_sorted['cumulative_users_pct'] = user_sorted['cumulative_users'] / len(user_sorted) * 100
    
    user_sorted['cumulative_revenue'] = user_sorted['total_revenue'].cumsum()
    user_sorted['cumulative_revenue_pct'] = user_sorted['cumulative_revenue'] / user_sorted['total_revenue'].sum() * 100
    
    user_sorted['cumulative_profit'] = user_sorted['profit'].cumsum()
    user_sorted['cumulative_profit_pct'] = user_sorted['cumulative_profit'] / user_sorted['profit'].sum() * 100
    
    return user_sorted

def calculate_segment_summary(user_metrics):
    segment_summary = user_metrics.groupby('ltv_segment').agg(
        user_count=('user_id', 'count'),
        avg_recency_days=('recency_days', 'mean'),
        avg_purchase_frequency=('purchase_frequency', 'mean'),
        avg_total_revenue=('total_revenue', 'mean'),
        total_revenue=('total_revenue', 'sum'),
        avg_profit=('profit', 'mean'),
        total_profit=('profit', 'sum'),
        avg_r_score=('r_score', 'mean'),
        avg_f_score=('f_score', 'mean'),
        avg_m_score=('m_score', 'mean'),
        avg_rfm_weighted_score=('rfm_weighted_score', 'mean'),
        avg_rfm_total_score=('rfm_total_score', 'mean')
    ).reset_index()
    
    total_users = user_metrics['user_id'].nunique()
    total_revenue = user_metrics['total_revenue'].sum()
    total_profit = user_metrics['profit'].sum()
    
    segment_summary['user_percentage'] = segment_summary['user_count'] / total_users * 100
    segment_summary['revenue_percentage'] = segment_summary['total_revenue'] / total_revenue * 100
    segment_summary['profit_percentage'] = segment_summary['total_profit'] / total_profit * 100
    
    segment_order = ['low', 'medium', 'high']
    segment_summary['ltv_segment'] = pd.Categorical(segment_summary['ltv_segment'], 
                                                      categories=segment_order, 
                                                      ordered=True)
    segment_summary = segment_summary.sort_values('ltv_segment')
    
    return segment_summary

def generate_dynamic_profiles(user_metrics, segment_summary):
    overall_avg_recency = user_metrics['recency_days'].mean()
    overall_avg_frequency = user_metrics['purchase_frequency'].mean()
    overall_avg_revenue = user_metrics['total_revenue'].mean()
    overall_avg_profit = user_metrics['profit'].mean()
    overall_avg_r = user_metrics['r_score'].mean()
    overall_avg_f = user_metrics['f_score'].mean()
    overall_avg_m = user_metrics['m_score'].mean()
    
    profiles = {}
    
    for segment in ['low', 'medium', 'high']:
        segment_data = user_metrics[user_metrics['ltv_segment'] == segment]
        segment_stats = segment_summary[segment_summary['ltv_segment'] == segment].iloc[0]
        
        avg_recency = segment_stats['avg_recency_days']
        avg_frequency = segment_stats['avg_purchase_frequency']
        avg_revenue = segment_stats['avg_total_revenue']
        avg_profit = segment_stats['avg_profit']
        avg_r = segment_stats['avg_r_score']
        avg_f = segment_stats['avg_f_score']
        avg_m = segment_stats['avg_m_score']
        
        recency_compare = "比整体用户更近" if avg_recency < overall_avg_recency else "比整体用户更远"
        frequency_compare = "高于" if avg_frequency > overall_avg_frequency else "低于"
        revenue_compare = "高于" if avg_revenue > overall_avg_revenue else "低于"
        
        characteristics = []
        characteristics.append(f"最近购买平均 {avg_recency:.0f} 天前，{recency_compare}（整体平均 {overall_avg_recency:.0f} 天）")
        characteristics.append(f"平均购买频次 {avg_frequency:.1f} 次，{frequency_compare} 整体水平（整体平均 {overall_avg_frequency:.1f} 次）")
        characteristics.append(f"平均消费金额 ¥{avg_revenue:,.0f}，{revenue_compare} 整体水平（整体平均 ¥{overall_avg_revenue:,.0f}）")
        characteristics.append(f"平均利润 ¥{avg_profit:,.0f}（整体平均 ¥{overall_avg_profit:,.0f}）")
        characteristics.append(f"RFM加权得分: {segment_stats['avg_rfm_weighted_score']:.2f} (R权重={R_WEIGHT}, F权重={F_WEIGHT}, M权重={M_WEIGHT})")
        characteristics.append(f"RFM得分分布: 最近度(R) {avg_r:.1f}分, 频次(F) {avg_f:.1f}分, 金额(M) {avg_m:.1f}分")
        
        if segment == 'high':
            segment_name = '高价值用户 (前20%)'
            characteristics.append("核心特征：头部用户，贡献主要收入和利润，需重点维护")
        elif segment == 'medium':
            segment_name = '中价值用户 (中间30%)'
            characteristics.append("核心特征：中间梯队，有提升潜力，可通过营销活动转化为高价值用户")
        else:
            segment_name = '低价值用户 (后50%)'
            characteristics.append("核心特征：尾部用户，贡献有限，可分析流失原因或进行唤醒营销")
        
        profiles[segment] = {
            'segment_name': segment_name,
            'user_count': int(segment_stats['user_count']),
            'user_percentage': round(segment_stats['user_percentage'], 1),
            'total_revenue': round(segment_stats['total_revenue'], 2),
            'revenue_percentage': round(segment_stats['revenue_percentage'], 1),
            'total_profit': round(segment_stats['total_profit'], 2),
            'profit_percentage': round(segment_stats['profit_percentage'], 1),
            'avg_recency_days': round(avg_recency, 1),
            'avg_purchase_frequency': round(avg_frequency, 1),
            'avg_total_revenue': round(avg_revenue, 2),
            'avg_profit': round(avg_profit, 2),
            'avg_r_score': round(avg_r, 1),
            'avg_f_score': round(avg_f, 1),
            'avg_m_score': round(avg_m, 1),
            'avg_rfm_weighted_score': round(segment_stats['avg_rfm_weighted_score'], 2),
            'avg_rfm_total_score': round(segment_stats['avg_rfm_total_score'], 1),
            'characteristics': characteristics
        }
    
    return profiles, {
        'overall_avg_recency': round(overall_avg_recency, 1),
        'overall_avg_frequency': round(overall_avg_frequency, 1),
        'overall_avg_revenue': round(overall_avg_revenue, 2),
        'overall_avg_profit': round(overall_avg_profit, 2),
        'overall_avg_r': round(overall_avg_r, 1),
        'overall_avg_f': round(overall_avg_f, 1),
        'overall_avg_m': round(overall_avg_m, 1)
    }

def create_triple_bar_chart(segment_summary, output_path='segment_comparison_chart.png'):
    chinese_font = find_chinese_font()
    
    if chinese_font:
        plt.rcParams['font.family'] = chinese_font.get_name()
        plt.rcParams['axes.unicode_minus'] = False
        title_font = chinese_font
        label_font = chinese_font
        tick_font = chinese_font
    else:
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['axes.unicode_minus'] = False
        title_font = None
        label_font = None
        tick_font = None
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    segments = segment_summary['ltv_segment'].tolist()
    x = np.arange(len(segments))
    width = 0.25
    
    user_percentages = segment_summary['user_percentage'].tolist()
    revenue_percentages = segment_summary['revenue_percentage'].tolist()
    profit_percentages = segment_summary['profit_percentage'].tolist()
    
    bars1 = ax.bar(x - width, user_percentages, width, 
                   label='人数占比 (%)', color='#3498db', alpha=0.85, edgecolor='white', linewidth=1.5)
    bars2 = ax.bar(x, revenue_percentages, width, 
                   label='收入贡献占比 (%)', color='#e74c3c', alpha=0.85, edgecolor='white', linewidth=1.5)
    bars3 = ax.bar(x + width, profit_percentages, width, 
                   label='利润贡献占比 (%)', color='#2ecc71', alpha=0.85, edgecolor='white', linewidth=1.5)
    
    if title_font:
        ax.set_title('不同LTV用户群体的人数、收入、利润贡献对比', 
                    fontproperties=title_font, fontsize=18, fontweight='bold', pad=25)
        ax.set_xlabel('LTV 用户群体', fontproperties=label_font, fontsize=14)
        ax.set_ylabel('占比 (%)', fontproperties=label_font, fontsize=14)
    else:
        ax.set_title('User Count, Revenue, Profit Contribution by LTV Segment', 
                    fontsize=18, fontweight='bold', pad=25)
        ax.set_xlabel('LTV User Segment', fontsize=14)
        ax.set_ylabel('Percentage (%)', fontsize=14)
    
    xtick_labels = ['低价值 (后50%)', '中价值 (中间30%)', '高价值 (前20%)']
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, fontproperties=tick_font if tick_font else None, fontsize=12)
    
    ax.legend(prop=label_font if label_font else {'size': 12}, fontsize=12, loc='upper right')
    ax.set_ylim(0, max(max(user_percentages), max(revenue_percentages), max(profit_percentages)) * 1.25)
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    def add_labels(bars, offset=0):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(offset, 5),
                        textcoords="offset points",
                        ha='center', va='bottom', 
                        fontproperties=tick_font if tick_font else None,
                        fontsize=11, fontweight='semibold', color=bar.get_facecolor())
    
    add_labels(bars1, offset=-5)
    add_labels(bars2, offset=0)
    add_labels(bars3, offset=5)
    
    highlight_text = f"前20%高价值用户贡献了 {revenue_percentages[2]:.1f}% 的收入和 {profit_percentages[2]:.1f}% 的利润！"
    if title_font:
        ax.text(0.5, -0.15, highlight_text, transform=ax.transAxes, 
                ha='center', fontproperties=title_font, fontsize=13, 
                color='#e74c3c', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='#fdecea', alpha=0.8, edgecolor='none'))
    else:
        ax.text(0.5, -0.15, highlight_text, transform=ax.transAxes, 
                ha='center', fontsize=13, 
                color='#e74c3c', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='#fdecea', alpha=0.8, edgecolor='none'))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"对比柱状图已保存到: {output_path}")
    return output_path

def create_pareto_chart(user_metrics, output_path='pareto_chart.png'):
    chinese_font = find_chinese_font()
    
    if chinese_font:
        plt.rcParams['font.family'] = chinese_font.get_name()
        plt.rcParams['axes.unicode_minus'] = False
        title_font = chinese_font
        label_font = chinese_font
        tick_font = chinese_font
    else:
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['axes.unicode_minus'] = False
        title_font = None
        label_font = None
        tick_font = None
    
    pareto_data = calculate_pareto_data(user_metrics)
    
    fig, ax1 = plt.subplots(figsize=(16, 10))
    
    user_percentages = pareto_data['cumulative_users_pct'].tolist()
    revenue_percentages = pareto_data['cumulative_revenue_pct'].tolist()
    profit_percentages = pareto_data['cumulative_profit_pct'].tolist()
    
    sample_step = max(1, len(user_percentages) // 100)
    x = user_percentages[::sample_step]
    y_revenue = revenue_percentages[::sample_step]
    y_profit = profit_percentages[::sample_step]
    
    bars = ax1.bar(x, [1] * len(x), width=1.5, color='#3498db', alpha=0.15, label='用户占比')
    
    ax2 = ax1.twinx()
    
    line1, = ax2.plot(x, y_revenue, color='#e74c3c', linewidth=3, marker='o', markersize=4, markevery=10, label='累计收入占比')
    line2, = ax2.plot(x, y_profit, color='#2ecc71', linewidth=3, marker='s', markersize=4, markevery=10, label='累计利润占比')
    
    ax2.axhline(y=80, color='#f39c12', linestyle='--', linewidth=2, alpha=0.8, label='80%线')
    
    ax2.axvline(x=20, color='#e74c3c', linestyle=':', linewidth=2, alpha=0.7)
    ax2.axvline(x=50, color='#3498db', linestyle=':', linewidth=2, alpha=0.7)
    
    high_value_revenue = pareto_data[pareto_data['cumulative_users_pct'] <= 20]['cumulative_revenue_pct'].iloc[-1] if len(pareto_data[pareto_data['cumulative_users_pct'] <= 20]) > 0 else 0
    high_value_profit = pareto_data[pareto_data['cumulative_users_pct'] <= 20]['cumulative_profit_pct'].iloc[-1] if len(pareto_data[pareto_data['cumulative_users_pct'] <= 20]) > 0 else 0
    
    if title_font:
        ax1.set_title('用户价值帕累托分析图 (前20%用户贡献主要收入)', 
                     fontproperties=title_font, fontsize=18, fontweight='bold', pad=25)
        ax1.set_xlabel('累计用户占比 (%)', fontproperties=label_font, fontsize=14)
        ax1.set_ylabel('用户分布', fontproperties=label_font, fontsize=14)
        ax2.set_ylabel('累计收入/利润占比 (%)', fontproperties=label_font, fontsize=14)
    else:
        ax1.set_title('Pareto Analysis: Top 20% Users Contribute Most Revenue', 
                     fontsize=18, fontweight='bold', pad=25)
        ax1.set_xlabel('Cumulative Users (%)', fontsize=14)
        ax1.set_ylabel('User Distribution', fontsize=14)
        ax2.set_ylabel('Cumulative Revenue/Profit (%)', fontsize=14)
    
    ax1.set_ylim(0, 1.05)
    ax2.set_ylim(0, 105)
    ax1.set_xlim(0, 100)
    
    ax1.set_yticks([])
    ax2.set_xticks(np.arange(0, 101, 10))
    ax2.set_yticks(np.arange(0, 101, 10))
    
    ax2.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
    ax2.set_axisbelow(True)
    
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    
    lines = [line1, line2]
    labels = [line1.get_label(), line2.get_label()]
    
    if title_font:
        ax2.legend(lines, labels, prop=label_font if label_font else {'size': 12}, 
                   loc='lower right', fontsize=12)
    else:
        ax2.legend(lines, labels, loc='lower right', fontsize=12)
    
    annotations = []
    if title_font:
        annotations.append(f"前20%用户贡献: 收入 {high_value_revenue:.1f}%, 利润 {high_value_profit:.1f}%")
    else:
        annotations.append(f"Top 20% users contribute: Revenue {high_value_revenue:.1f}%, Profit {high_value_profit:.1f}%")
    
    annotations.append("80/20法则 (帕累托效应)")
    
    for i, text in enumerate(annotations):
        y_pos = 0.95 - i * 0.08
        if title_font:
            ax1.text(0.02, y_pos, text, transform=ax1.transAxes,
                    fontproperties=title_font, fontsize=12,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#ddd'))
        else:
            ax1.text(0.02, y_pos, text, transform=ax1.transAxes,
                    fontsize=12,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#ddd'))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"帕累托图已保存到: {output_path}")
    return output_path, high_value_revenue, high_value_profit

def print_results(user_metrics, segment_summary, profiles, overall_stats, 
                  r_quantiles, f_quantiles, m_quantiles,
                  high_value_revenue, high_value_profit):
    print("=" * 100)
    print("RFM 用户价值分析报告 (修正版)")
    print("=" * 100)
    
    print(f"\n【RFM权重配置】")
    print(f"  - 最近度(R)权重: {R_WEIGHT} (最重要)")
    print(f"  - 频次(F)权重: {F_WEIGHT}")
    print(f"  - 金额(M)权重: {M_WEIGHT}")
    
    print(f"\n【分群规则（按收入贡献排序）】")
    print(f"  - 高价值用户: 前 {HIGH_VALUE_PERCENT*100:.0f}% 用户（按消费金额降序）")
    print(f"  - 中价值用户: 中间 {MEDIUM_VALUE_PERCENT*100:.0f}% 用户")
    print(f"  - 低价值用户: 后 {LOW_VALUE_PERCENT*100:.0f}% 用户")
    
    print(f"\n【帕累托分析关键发现】")
    print(f"  - 前20%高价值用户贡献了 {high_value_revenue:.1f}% 的收入和 {high_value_profit:.1f}% 的利润！")
    
    print(f"\n【RFM打分规则】")
    print(f"  R (最近购买天数，越小越好) 分位数阈值:")
    print(f"    5分: <= {r_quantiles[0.2]:.0f}天, 4分: <= {r_quantiles[0.4]:.0f}天, 3分: <= {r_quantiles[0.6]:.0f}天, 2分: <= {r_quantiles[0.8]:.0f}天, 1分: > {r_quantiles[0.8]:.0f}天")
    print(f"  F (购买频次，越大越好) 分位数阈值:")
    print(f"    5分: >= {f_quantiles[0.8]:.0f}次, 4分: >= {f_quantiles[0.6]:.0f}次, 3分: >= {f_quantiles[0.4]:.0f}次, 2分: >= {f_quantiles[0.2]:.0f}次, 1分: < {f_quantiles[0.2]:.0f}次")
    print(f"  M (消费金额，越大越好) 分位数阈值:")
    print(f"    5分: >= ¥{m_quantiles[0.8]:,.0f}, 4分: >= ¥{m_quantiles[0.6]:,.0f}, 3分: >= ¥{m_quantiles[0.4]:,.0f}, 2分: >= ¥{m_quantiles[0.2]:,.0f}, 1分: < ¥{m_quantiles[0.2]:,.0f}")
    
    print(f"\n【整体用户统计】")
    print(f"  - 总用户数: {len(user_metrics)} 人")
    print(f"  - 总收入: ¥{user_metrics['total_revenue'].sum():,.0f}")
    print(f"  - 总利润: ¥{user_metrics['profit'].sum():,.0f}")
    print(f"  - 平均最近购买天数: {overall_stats['overall_avg_recency']} 天")
    print(f"  - 平均购买频次: {overall_stats['overall_avg_frequency']} 次")
    print(f"  - 平均消费金额: ¥{overall_stats['overall_avg_revenue']:,.0f}")
    print(f"  - 平均利润: ¥{overall_stats['overall_avg_profit']:,.0f}")
    
    print(f"\n【各群体详细画像】")
    for segment in ['high', 'medium', 'low']:
        prof = profiles[segment]
        print(f"\n{'-' * 90}")
        print(f"{prof['segment_name']}")
        print(f"{'-' * 90}")
        print(f"  基本信息:")
        print(f"    - 用户数: {prof['user_count']} 人 ({prof['user_percentage']}%)")
        print(f"    - 收入贡献: {prof['revenue_percentage']}% (总收入: ¥{prof['total_revenue']:,.0f})")
        print(f"    - 利润贡献: {prof['profit_percentage']}% (总利润: ¥{prof['total_profit']:,.0f})")
        print(f"  核心指标:")
        print(f"    - 平均最近购买天数: {prof['avg_recency_days']} 天")
        print(f"    - 平均购买频次: {prof['avg_purchase_frequency']} 次")
        print(f"    - 平均消费金额: ¥{prof['avg_total_revenue']:,.0f}")
        print(f"    - 平均利润: ¥{prof['avg_profit']:,.0f}")
        print(f"  RFM得分:")
        print(f"    - 加权综合得分: {prof['avg_rfm_weighted_score']:.2f}")
        print(f"    - 最近度(R): {prof['avg_r_score']} 分")
        print(f"    - 频次(F): {prof['avg_f_score']} 分")
        print(f"    - 金额(M): {prof['avg_m_score']} 分")
        print(f"  特征描述:")
        for char in prof['characteristics']:
            print(f"    * {char}")
    
    print(f"\n【数据明细保存】")
    user_metrics.to_csv('user_ltv_segments.csv', index=False, encoding='utf-8')
    print("  - 用户RFM分群数据已保存到: user_ltv_segments.csv")
    
    segment_summary.to_csv('segment_summary.csv', index=False, encoding='utf-8')
    print("  - 群体统计摘要已保存到: segment_summary.csv")
    
    pareto_data = calculate_pareto_data(user_metrics)
    pareto_data.to_csv('pareto_analysis.csv', index=False, encoding='utf-8')
    print("  - 帕累托分析数据已保存到: pareto_analysis.csv")
    
    print(f"\n【生成的图表】")
    print("  - segment_comparison_chart.png: 人数、收入、利润贡献对比柱状图")
    print("  - pareto_chart.png: 帕累托分析图（累计收入/利润曲线）")

def main():
    print("开始执行RFM用户价值分析（修正版）...")
    print(f"配置: R权重={R_WEIGHT}, F权重={F_WEIGHT}, M权重={M_WEIGHT}")
    print(f"分群: 前20%高价值, 中间30%中价值, 后50%低价值")
    
    df = load_data()
    print(f"\n加载订单数据，共 {len(df)} 条记录，日期范围: {df['order_date'].min().strftime('%Y-%m-%d')} 至 {df['order_date'].max().strftime('%Y-%m-%d')}")
    
    user_metrics = calculate_rfm_metrics(df)
    print(f"计算RFM基础指标，共 {len(user_metrics)} 个用户")
    
    user_metrics, r_quantiles, f_quantiles, m_quantiles = calculate_weighted_rfm_scores(user_metrics)
    print(f"完成加权RFM打分 (R={R_WEIGHT}, F={F_WEIGHT}, M={M_WEIGHT})")
    
    user_metrics = segment_users_by_revenue_contribution(user_metrics)
    print(f"完成用户分群（按收入贡献排序: 前20%/中间30%/后50%）")
    
    segment_summary = calculate_segment_summary(user_metrics)
    
    chart1_path = create_triple_bar_chart(segment_summary)
    chart2_path, high_value_revenue, high_value_profit = create_pareto_chart(user_metrics)
    
    profiles, overall_stats = generate_dynamic_profiles(user_metrics, segment_summary)
    
    print_results(user_metrics, segment_summary, profiles, overall_stats,
                  r_quantiles, f_quantiles, m_quantiles,
                  high_value_revenue, high_value_profit)
    
    print("\n" + "=" * 100)
    print("RFM分析完成！")
    print("=" * 100)
    
    return user_metrics, segment_summary, profiles, [chart1_path, chart2_path]

if __name__ == "__main__":
    main()
