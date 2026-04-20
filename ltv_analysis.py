import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime

def load_data(file_path='orders_data.csv'):
    df = pd.read_csv(file_path, encoding='utf-8')
    df['order_date'] = pd.to_datetime(df['order_date'])
    return df

def calculate_rfm(df):
    analysis_date = df['order_date'].max() + pd.Timedelta(days=1)
    
    user_metrics = df.groupby('user_id').agg(
        last_purchase_date=('order_date', 'max'),
        purchase_frequency=('order_date', 'count'),
        total_revenue=('order_amount', 'sum'),
        total_cost=('cost', 'sum')
    ).reset_index()
    
    user_metrics['recency_days'] = (analysis_date - user_metrics['last_purchase_date']).dt.days
    user_metrics['ltv'] = user_metrics['total_revenue'] - user_metrics['total_cost']
    
    return user_metrics

def segment_users(user_metrics):
    ltv_quantiles = user_metrics['ltv'].quantile([0.33, 0.66])
    low_threshold = ltv_quantiles[0.33]
    high_threshold = ltv_quantiles[0.66]
    
    def assign_segment(row):
        if row['ltv'] >= high_threshold:
            return 'high'
        elif row['ltv'] >= low_threshold:
            return 'medium'
        else:
            return 'low'
    
    user_metrics['ltv_segment'] = user_metrics.apply(assign_segment, axis=1)
    
    return user_metrics, low_threshold, high_threshold

def calculate_segment_summary(user_metrics):
    segment_summary = user_metrics.groupby('ltv_segment').agg(
        user_count=('user_id', 'count'),
        avg_ltv=('ltv', 'mean'),
        total_ltv=('ltv', 'sum'),
        avg_recency=('recency_days', 'mean'),
        avg_frequency=('purchase_frequency', 'mean'),
        avg_total_revenue=('total_revenue', 'mean')
    ).reset_index()
    
    total_users = user_metrics['user_id'].nunique()
    total_ltv = user_metrics['ltv'].sum()
    
    segment_summary['user_percentage'] = segment_summary['user_count'] / total_users * 100
    segment_summary['ltv_percentage'] = segment_summary['total_ltv'] / total_ltv * 100
    
    segment_order = ['low', 'medium', 'high']
    segment_summary['ltv_segment'] = pd.Categorical(segment_summary['ltv_segment'], 
                                                      categories=segment_order, 
                                                      ordered=True)
    segment_summary = segment_summary.sort_values('ltv_segment')
    
    return segment_summary

def create_visualization(segment_summary, output_path='ltv_segmentation_chart.png'):
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    segments = segment_summary['ltv_segment'].tolist()
    x = np.arange(len(segments))
    width = 0.35
    
    user_percentages = segment_summary['user_percentage'].tolist()
    ltv_percentages = segment_summary['ltv_percentage'].tolist()
    
    bars1 = ax.bar(x - width/2, user_percentages, width, 
                   label='人数占比 (%)', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, ltv_percentages, width, 
                   label='收入贡献占比 (%)', color='#e74c3c', alpha=0.8)
    
    ax.set_xlabel('LTV 用户群体', fontsize=12)
    ax.set_ylabel('占比 (%)', fontsize=12)
    ax.set_title('不同LTV用户群体的人数占比与收入贡献占比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['低价值 (Low)', '中价值 (Medium)', '高价值 (High)'])
    ax.legend(fontsize=10)
    ax.set_ylim(0, max(max(user_percentages), max(ltv_percentages)) * 1.15)
    
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)
    
    add_labels(bars1)
    add_labels(bars2)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"图表已保存到: {output_path}")
    return output_path

def generate_segment_profiles(user_metrics, segment_summary):
    profiles = {}
    
    for segment in ['low', 'medium', 'high']:
        segment_data = user_metrics[user_metrics['ltv_segment'] == segment]
        segment_stats = segment_summary[segment_summary['ltv_segment'] == segment].iloc[0]
        
        profiles[segment] = {
            'segment_name': '高价值用户' if segment == 'high' else 
                           ('中价值用户' if segment == 'medium' else '低价值用户'),
            'user_count': int(segment_stats['user_count']),
            'user_percentage': round(segment_stats['user_percentage'], 1),
            'total_ltv': round(segment_stats['total_ltv'], 2),
            'ltv_percentage': round(segment_stats['ltv_percentage'], 1),
            'avg_ltv': round(segment_stats['avg_ltv'], 2),
            'avg_recency_days': round(segment_stats['avg_recency'], 1),
            'avg_purchase_frequency': round(segment_stats['avg_frequency'], 1),
            'avg_total_revenue': round(segment_stats['avg_total_revenue'], 2),
            'characteristics': []
        }
        
        if segment == 'high':
            profiles[segment]['characteristics'] = [
                '购买频次高，消费能力强',
                '最近购买时间近，活跃度高',
                '对品牌忠诚度高，是核心利润贡献者',
                '需要重点维护和提供个性化服务'
            ]
        elif segment == 'medium':
            profiles[segment]['characteristics'] = [
                '购买频次和消费能力中等',
                '有一定的活跃度，但不如高价值用户',
                '是潜在的高价值用户群体',
                '可以通过营销活动提升其价值'
            ]
        else:
            profiles[segment]['characteristics'] = [
                '购买频次低，消费能力有限',
                '最近购买时间较远，活跃度低',
                '可能是一次性购买或流失用户',
                '需要唤醒营销或分析流失原因'
            ]
    
    return profiles

def print_results(user_metrics, segment_summary, profiles, low_threshold, high_threshold):
    print("=" * 80)
    print("LTV 用户分析报告")
    print("=" * 80)
    
    print(f"\n【分群阈值】")
    print(f"- 低价值用户 LTV: < {low_threshold:.2f}")
    print(f"- 中价值用户 LTV: {low_threshold:.2f} - {high_threshold:.2f}")
    print(f"- 高价值用户 LTV: >= {high_threshold:.2f}")
    
    print(f"\n【各群体统计摘要】")
    for segment in ['low', 'medium', 'high']:
        prof = profiles[segment]
        print(f"\n{prof['segment_name']} (LTV: {segment}):")
        print(f"  - 用户数: {prof['user_count']} 人 ({prof['user_percentage']}%)")
        print(f"  - 收入贡献: {prof['ltv_percentage']}%")
        print(f"  - 平均 LTV: ¥{prof['avg_ltv']:.2f}")
        print(f"  - 平均购买频次: {prof['avg_purchase_frequency']:.1f} 次")
        print(f"  - 平均最近购买天数: {prof['avg_recency_days']:.1f} 天")
        print(f"  - 特征描述:")
        for char in prof['characteristics']:
            print(f"    * {char}")
    
    print(f"\n【数据明细保存】")
    user_metrics.to_csv('user_ltv_segments.csv', index=False, encoding='utf-8')
    print("  - 用户LTV分群数据已保存到: user_ltv_segments.csv")
    
    segment_summary.to_csv('segment_summary.csv', index=False, encoding='utf-8')
    print("  - 群体统计摘要已保存到: segment_summary.csv")

def main():
    print("开始执行LTV分析...")
    
    df = load_data()
    print(f"加载订单数据，共 {len(df)} 条记录")
    
    user_metrics = calculate_rfm(df)
    print(f"计算RFM指标，共 {len(user_metrics)} 个用户")
    
    user_metrics, low_threshold, high_threshold = segment_users(user_metrics)
    print(f"完成用户分群")
    
    segment_summary = calculate_segment_summary(user_metrics)
    
    chart_path = create_visualization(segment_summary)
    
    profiles = generate_segment_profiles(user_metrics, segment_summary)
    
    print_results(user_metrics, segment_summary, profiles, low_threshold, high_threshold)
    
    print("\n" + "=" * 80)
    print("LTV分析完成！")
    print("=" * 80)
    
    return user_metrics, segment_summary, profiles, chart_path

if __name__ == "__main__":
    main()
