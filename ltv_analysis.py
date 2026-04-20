import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from matplotlib.font_manager import FontProperties
import os
import platform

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

def calculate_rfm_scores(user_metrics):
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
    
    user_metrics['rfm_total_score'] = user_metrics['r_score'] + user_metrics['f_score'] + user_metrics['m_score']
    
    return user_metrics, r_quantiles, f_quantiles, m_quantiles

def segment_users_by_rfm(user_metrics):
    rfm_quantiles = user_metrics['rfm_total_score'].quantile([0.33, 0.66])
    low_threshold = rfm_quantiles[0.33]
    high_threshold = rfm_quantiles[0.66]
    
    def assign_segment(row):
        if row['rfm_total_score'] >= high_threshold:
            return 'high'
        elif row['rfm_total_score'] >= low_threshold:
            return 'medium'
        else:
            return 'low'
    
    user_metrics['ltv_segment'] = user_metrics.apply(assign_segment, axis=1)
    
    return user_metrics, low_threshold, high_threshold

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
        avg_rfm_total_score=('rfm_total_score', 'mean')
    ).reset_index()
    
    total_users = user_metrics['user_id'].nunique()
    total_revenue = user_metrics['total_revenue'].sum()
    
    segment_summary['user_percentage'] = segment_summary['user_count'] / total_users * 100
    segment_summary['revenue_percentage'] = segment_summary['total_revenue'] / total_revenue * 100
    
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
        avg_r = segment_stats['avg_r_score']
        avg_f = segment_stats['avg_f_score']
        avg_m = segment_stats['avg_m_score']
        
        recency_compare = "比整体用户更近" if avg_recency < overall_avg_recency else "比整体用户更远"
        frequency_compare = "高于" if avg_frequency > overall_avg_frequency else "低于"
        revenue_compare = "高于" if avg_revenue > overall_avg_revenue else "低于"
        
        characteristics = []
        characteristics.append(f"最近购买平均 {avg_recency:.0f} 天前，{recency_compare}（整体平均 {overall_avg_recency:.0f} 天）")
        characteristics.append(f"平均购买频次 {avg_frequency:.1f} 次，{frequency_compare} 整体水平（整体平均 {overall_avg_frequency:.1f} 次）")
        characteristics.append(f"平均消费金额 ¥{avg_revenue:.0f}，{revenue_compare} 整体水平（整体平均 ¥{overall_avg_revenue:.0f}）")
        characteristics.append(f"RFM得分分布: 最近度(R) {avg_r:.1f}分, 频次(F) {avg_f:.1f}分, 金额(M) {avg_m:.1f}分")
        
        if segment == 'high':
            segment_name = '高价值用户'
            if avg_r >= 4 and avg_f >= 4 and avg_m >= 4:
                characteristics.append("核心特征：三个维度都表现优秀，是最优质的用户群体")
            elif avg_r >= 4:
                characteristics.append("核心特征：活跃度高，最近购买频繁")
            else:
                characteristics.append("核心特征：消费能力强，是主要收入来源")
        elif segment == 'medium':
            segment_name = '中价值用户'
            characteristics.append("核心特征：各项指标处于中等水平，有提升潜力")
        else:
            segment_name = '低价值用户'
            if avg_r <= 2:
                characteristics.append("核心特征：长时间未购买，可能已流失或处于休眠状态")
            else:
                characteristics.append("核心特征：消费频次低、金额小，需要激活和培育")
        
        profiles[segment] = {
            'segment_name': segment_name,
            'user_count': int(segment_stats['user_count']),
            'user_percentage': round(segment_stats['user_percentage'], 1),
            'total_revenue': round(segment_stats['total_revenue'], 2),
            'revenue_percentage': round(segment_stats['revenue_percentage'], 1),
            'avg_recency_days': round(avg_recency, 1),
            'avg_purchase_frequency': round(avg_frequency, 1),
            'avg_total_revenue': round(avg_revenue, 2),
            'avg_profit': round(segment_stats['avg_profit'], 2),
            'avg_r_score': round(avg_r, 1),
            'avg_f_score': round(avg_f, 1),
            'avg_m_score': round(avg_m, 1),
            'avg_rfm_total_score': round(segment_stats['avg_rfm_total_score'], 1),
            'characteristics': characteristics
        }
    
    return profiles, {
        'overall_avg_recency': round(overall_avg_recency, 1),
        'overall_avg_frequency': round(overall_avg_frequency, 1),
        'overall_avg_revenue': round(overall_avg_revenue, 2),
        'overall_avg_r': round(overall_avg_r, 1),
        'overall_avg_f': round(overall_avg_f, 1),
        'overall_avg_m': round(overall_avg_m, 1)
    }

def create_visualization(segment_summary, output_path='ltv_segmentation_chart.png'):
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
    
    fig, ax = plt.subplots(figsize=(14, 9))
    
    segments = segment_summary['ltv_segment'].tolist()
    x = np.arange(len(segments))
    width = 0.35
    
    user_percentages = segment_summary['user_percentage'].tolist()
    revenue_percentages = segment_summary['revenue_percentage'].tolist()
    
    bars1 = ax.bar(x - width/2, user_percentages, width, 
                   label='人数占比 (%)', color='#3498db', alpha=0.85, edgecolor='white', linewidth=1.5)
    bars2 = ax.bar(x + width/2, revenue_percentages, width, 
                   label='收入贡献占比 (%)', color='#e74c3c', alpha=0.85, edgecolor='white', linewidth=1.5)
    
    if title_font:
        ax.set_title('不同LTV用户群体的人数占比与收入贡献占比', 
                    fontproperties=title_font, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('LTV 用户群体', fontproperties=label_font, fontsize=12)
        ax.set_ylabel('占比 (%)', fontproperties=label_font, fontsize=12)
    else:
        ax.set_title('User Percentage vs Revenue Contribution by LTV Segment', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('LTV User Segment', fontsize=12)
        ax.set_ylabel('Percentage (%)', fontsize=12)
    
    xtick_labels = ['低价值 (Low)', '中价值 (Medium)', '高价值 (High)']
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, fontproperties=tick_font if tick_font else None, fontsize=11)
    
    ax.legend(prop=label_font if label_font else {'size': 11}, fontsize=11)
    ax.set_ylim(0, max(max(user_percentages), max(revenue_percentages)) * 1.2)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 5),
                        textcoords="offset points",
                        ha='center', va='bottom', 
                        fontproperties=tick_font if tick_font else None,
                        fontsize=10, fontweight='semibold')
    
    add_labels(bars1)
    add_labels(bars2)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"图表已保存到: {output_path}")
    return output_path

def print_results(user_metrics, segment_summary, profiles, overall_stats, 
                  low_threshold, high_threshold, r_quantiles, f_quantiles, m_quantiles):
    print("=" * 90)
    print("RFM 用户价值分析报告")
    print("=" * 90)
    
    print(f"\n【RFM打分规则】")
    print(f"  R (最近购买天数，越小越好) 分位数阈值:")
    print(f"    5分: <= {r_quantiles[0.2]:.0f}天, 4分: <= {r_quantiles[0.4]:.0f}天, 3分: <= {r_quantiles[0.6]:.0f}天, 2分: <= {r_quantiles[0.8]:.0f}天, 1分: > {r_quantiles[0.8]:.0f}天")
    print(f"  F (购买频次，越大越好) 分位数阈值:")
    print(f"    5分: >= {f_quantiles[0.8]:.0f}次, 4分: >= {f_quantiles[0.6]:.0f}次, 3分: >= {f_quantiles[0.4]:.0f}次, 2分: >= {f_quantiles[0.2]:.0f}次, 1分: < {f_quantiles[0.2]:.0f}次")
    print(f"  M (消费金额，越大越好) 分位数阈值:")
    print(f"    5分: >= ¥{m_quantiles[0.8]:.0f}, 4分: >= ¥{m_quantiles[0.6]:.0f}, 3分: >= ¥{m_quantiles[0.4]:.0f}, 2分: >= ¥{m_quantiles[0.2]:.0f}, 1分: < ¥{m_quantiles[0.2]:.0f}")
    
    print(f"\n【分群阈值（基于RFM综合得分）】")
    print(f"  - 低价值用户: RFM综合得分 < {low_threshold}")
    print(f"  - 中价值用户: {low_threshold} <= RFM综合得分 < {high_threshold}")
    print(f"  - 高价值用户: RFM综合得分 >= {high_threshold}")
    
    print(f"\n【整体用户统计】")
    print(f"  - 总用户数: {len(user_metrics)} 人")
    print(f"  - 平均最近购买天数: {overall_stats['overall_avg_recency']} 天")
    print(f"  - 平均购买频次: {overall_stats['overall_avg_frequency']} 次")
    print(f"  - 平均消费金额: ¥{overall_stats['overall_avg_revenue']}")
    print(f"  - 平均RFM得分: R={overall_stats['overall_avg_r']}, F={overall_stats['overall_avg_f']}, M={overall_stats['overall_avg_m']}")
    
    print(f"\n【各群体详细画像】")
    for segment in ['low', 'medium', 'high']:
        prof = profiles[segment]
        print(f"\n{'-' * 70}")
        print(f"{prof['segment_name']} (LTV: {segment})")
        print(f"{'-' * 70}")
        print(f"  基本信息:")
        print(f"    - 用户数: {prof['user_count']} 人 ({prof['user_percentage']}%)")
        print(f"    - 收入贡献: {prof['revenue_percentage']}% (总收入: ¥{prof['total_revenue']:,.0f})")
        print(f"  RFM指标:")
        print(f"    - 平均最近购买天数: {prof['avg_recency_days']} 天")
        print(f"    - 平均购买频次: {prof['avg_purchase_frequency']} 次")
        print(f"    - 平均消费金额: ¥{prof['avg_total_revenue']:,.0f}")
        print(f"    - 平均利润: ¥{prof['avg_profit']:,.0f}")
        print(f"  RFM得分:")
        print(f"    - 最近度(R): {prof['avg_r_score']} 分")
        print(f"    - 频次(F): {prof['avg_f_score']} 分")
        print(f"    - 金额(M): {prof['avg_m_score']} 分")
        print(f"    - 综合得分: {prof['avg_rfm_total_score']} 分")
        print(f"  特征描述:")
        for char in prof['characteristics']:
            print(f"    * {char}")
    
    print(f"\n【数据明细保存】")
    user_metrics.to_csv('user_ltv_segments.csv', index=False, encoding='utf-8')
    print("  - 用户RFM分群数据已保存到: user_ltv_segments.csv")
    
    segment_summary.to_csv('segment_summary.csv', index=False, encoding='utf-8')
    print("  - 群体统计摘要已保存到: segment_summary.csv")

def main():
    print("开始执行RFM用户价值分析...")
    
    df = load_data()
    print(f"加载订单数据，共 {len(df)} 条记录，日期范围: {df['order_date'].min().strftime('%Y-%m-%d')} 至 {df['order_date'].max().strftime('%Y-%m-%d')}")
    
    user_metrics = calculate_rfm_metrics(df)
    print(f"计算RFM基础指标，共 {len(user_metrics)} 个用户")
    
    user_metrics, r_quantiles, f_quantiles, m_quantiles = calculate_rfm_scores(user_metrics)
    print(f"完成RFM五维打分")
    
    user_metrics, low_threshold, high_threshold = segment_users_by_rfm(user_metrics)
    print(f"完成用户分群")
    
    segment_summary = calculate_segment_summary(user_metrics)
    
    chart_path = create_visualization(segment_summary)
    
    profiles, overall_stats = generate_dynamic_profiles(user_metrics, segment_summary)
    
    print_results(user_metrics, segment_summary, profiles, overall_stats,
                  low_threshold, high_threshold, r_quantiles, f_quantiles, m_quantiles)
    
    print("\n" + "=" * 90)
    print("RFM分析完成！")
    print("=" * 90)
    
    return user_metrics, segment_summary, profiles, chart_path

if __name__ == "__main__":
    main()
