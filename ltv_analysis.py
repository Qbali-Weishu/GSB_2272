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

SEGMENT_LOW_THRESHOLD_QUANTILE = 0.33
SEGMENT_HIGH_THRESHOLD_QUANTILE = 0.66

CORPORATE_COLORS = {
    'primary': '#0066CC',
    'secondary': '#4DB8FF',
    'accent': '#FF6B35',
    'success': '#28A745',
    'warning': '#FFC107',
    'danger': '#DC3545',
    'dark': '#343A40',
    'light': '#F8F9FA'
}

VIOLET_PALETTE = [
    '#440154',
    '#21918C',
    '#FDE725'
]

def clean_old_charts():
    old_charts = [
        'ltv_segmentation_chart.png',
        'segment_comparison_chart.png',
        'pareto_chart.png'
    ]
    
    for chart in old_charts:
        if os.path.exists(chart):
            try:
                os.remove(chart)
                print(f"  已删除旧图表: {chart}")
            except:
                print(f"  警告: 无法删除旧图表 {chart}")

def find_renderable_chinese_font():
    system = platform.system()
    
    font_paths = []
    
    if system == 'Darwin':
        font_paths = [
            ('/System/Library/Fonts/PingFang.ttc', 'PingFang'),
            ('/System/Library/Fonts/STHeiti Light.ttc', 'STHeiti'),
            ('/System/Library/Fonts/Hiragino Sans GB.ttc', 'Hiragino'),
            ('/Library/Fonts/Arial Unicode.ttf', 'Arial Unicode'),
            ('/Library/Fonts/SimHei.ttf', 'SimHei'),
            ('/Library/Fonts/Microsoft/SimHei.ttf', 'SimHei')
        ]
    elif system == 'Windows':
        font_paths = [
            ('C:/Windows/Fonts/simhei.ttf', 'SimHei'),
            ('C:/Windows/Fonts/msyh.ttc', 'Microsoft YaHei'),
            ('C:/Windows/Fonts/simsun.ttc', 'SimSun'),
            ('C:/Windows/Fonts/msyhbd.ttc', 'Microsoft YaHei Bold')
        ]
    else:
        font_paths = [
            ('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf', 'Droid'),
            ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 'Noto'),
            ('/usr/share/fonts/truetype/wqy/wqy-microhei.ttc', 'WenQuanYi')
        ]
    
    for font_path, font_name in font_paths:
        if os.path.exists(font_path):
            try:
                font = FontProperties(fname=font_path)
                print(f"  找到字体: {font_name} ({font_path})")
                return font, font_name
            except Exception as e:
                print(f"  字体 {font_name} 存在但无法加载: {e}")
                continue
    
    print(f"  警告: 未找到可用的中文字体，将使用默认sans-serif字体")
    return None, None

def set_plot_style():
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.linewidth'] = 0.8
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['grid.linestyle'] = '--'
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['xtick.labelsize'] = 9
    plt.rcParams['ytick.labelsize'] = 9
    plt.rcParams['legend.fontsize'] = 9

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

def segment_users_by_weighted_rfm(user_metrics):
    weighted_quantiles = user_metrics['rfm_weighted_score'].quantile(
        [SEGMENT_LOW_THRESHOLD_QUANTILE, SEGMENT_HIGH_THRESHOLD_QUANTILE]
    )
    
    low_threshold = weighted_quantiles[SEGMENT_LOW_THRESHOLD_QUANTILE]
    high_threshold = weighted_quantiles[SEGMENT_HIGH_THRESHOLD_QUANTILE]
    
    def assign_segment(row):
        if row['rfm_weighted_score'] >= high_threshold:
            return 'high'
        elif row['rfm_weighted_score'] >= low_threshold:
            return 'medium'
        else:
            return 'low'
    
    user_metrics['ltv_segment'] = user_metrics.apply(assign_segment, axis=1)
    
    return user_metrics, low_threshold, high_threshold

def calculate_segment_summary(user_metrics):
    segment_summary = user_metrics.groupby('ltv_segment').agg(
        user_count=('user_id', 'count'),
        avg_recency_days=('recency_days', 'mean'),
        std_recency_days=('recency_days', 'std'),
        avg_purchase_frequency=('purchase_frequency', 'mean'),
        std_purchase_frequency=('purchase_frequency', 'std'),
        avg_total_revenue=('total_revenue', 'mean'),
        std_total_revenue=('total_revenue', 'std'),
        total_revenue=('total_revenue', 'sum'),
        avg_profit=('profit', 'mean'),
        std_profit=('profit', 'std'),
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

def calculate_pareto_data(user_metrics):
    user_sorted = user_metrics.sort_values('rfm_weighted_score', ascending=False).copy()
    
    user_sorted['cumulative_users'] = range(1, len(user_sorted) + 1)
    user_sorted['cumulative_users_pct'] = user_sorted['cumulative_users'] / len(user_sorted) * 100
    
    user_sorted['cumulative_revenue'] = user_sorted['total_revenue'].cumsum()
    user_sorted['cumulative_revenue_pct'] = user_sorted['cumulative_revenue'] / user_sorted['total_revenue'].sum() * 100
    
    user_sorted['cumulative_profit'] = user_sorted['profit'].cumsum()
    user_sorted['cumulative_profit_pct'] = user_sorted['cumulative_profit'] / user_sorted['profit'].sum() * 100
    
    return user_sorted

def moving_average(data, window=5):
    weights = np.repeat(1.0, window) / window
    smoothed = np.convolve(data, weights, 'same')
    return smoothed

def create_grouped_bar_chart_with_error_bars(segment_summary, chinese_font, font_name, output_path='segment_analysis_chart.png'):
    set_plot_style()
    
    if chinese_font:
        plt.rcParams['font.family'] = font_name if font_name else 'sans-serif'
        plt.rcParams['font.sans-serif'] = [font_name] if font_name else []
        plt.rcParams['axes.unicode_minus'] = False
        title_font = chinese_font
        label_font = chinese_font
        tick_font = chinese_font
        annotation_font = chinese_font
    else:
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['axes.unicode_minus'] = False
        title_font = None
        label_font = None
        tick_font = None
        annotation_font = None
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle('RFM加权得分用户分群分析', 
                 fontproperties=title_font if title_font else None,
                 fontsize=22, fontweight='bold', y=0.97)
    
    segments = ['低价值', '中价值', '高价值'] if font_name else ['Low', 'Medium', 'High']
    segment_indices = np.arange(3)
    
    colors = VIOLET_PALETTE
    
    ax1 = axes[0, 0]
    user_percentages = segment_summary['user_percentage'].tolist()
    revenue_percentages = segment_summary['revenue_percentage'].tolist()
    profit_percentages = segment_summary['profit_percentage'].tolist()
    
    width = 0.25
    bars1 = ax1.bar(segment_indices - width, user_percentages, width, 
                    label='人数占比' if font_name else 'User %', 
                    color=colors[0], alpha=0.9, edgecolor='white', linewidth=2)
    bars2 = ax1.bar(segment_indices, revenue_percentages, width, 
                    label='收入贡献' if font_name else 'Revenue %', 
                    color=colors[1], alpha=0.9, edgecolor='white', linewidth=2)
    bars3 = ax1.bar(segment_indices + width, profit_percentages, width, 
                    label='利润贡献' if font_name else 'Profit %', 
                    color=colors[2], alpha=0.9, edgecolor='white', linewidth=2)
    
    ax1.set_ylabel('占比 (%)', fontproperties=label_font if label_font else None, fontsize=16)
    ax1.set_title('各群体占比对比', fontproperties=title_font if title_font else None, fontsize=18, fontweight='semibold', pad=15)
    ax1.set_xticks(segment_indices)
    ax1.set_xticklabels(segments, fontproperties=tick_font if tick_font else None, fontsize=14)
    ax1.tick_params(axis='y', labelsize=12)
    ax1.legend(prop=label_font if label_font else {'size': 14}, loc='upper left')
    ax1.set_ylim(0, max(max(user_percentages), max(revenue_percentages), max(profit_percentages)) * 1.25)
    
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax1.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 5),
                        textcoords="offset points",
                        ha='center', va='bottom',
                        fontproperties=tick_font if tick_font else None,
                        fontsize=12, fontweight='semibold', color=bar.get_facecolor())
    
    ax2 = axes[0, 1]
    avg_revenues = segment_summary['avg_total_revenue'].tolist()
    std_revenues = segment_summary['std_total_revenue'].tolist()
    avg_profits = segment_summary['avg_profit'].tolist()
    std_profits = segment_summary['std_profit'].tolist()
    
    width = 0.35
    bars4 = ax2.bar(segment_indices - width/2, avg_revenues, width, 
                    yerr=std_revenues, capsize=12, error_kw={'elinewidth': 3, 'capthick': 2},
                    label='平均收入' if font_name else 'Avg Revenue', 
                    color=CORPORATE_COLORS['primary'], alpha=0.85, edgecolor='white', linewidth=2)
    bars5 = ax2.bar(segment_indices + width/2, avg_profits, width, 
                    yerr=std_profits, capsize=12, error_kw={'elinewidth': 3, 'capthick': 2},
                    label='平均利润' if font_name else 'Avg Profit', 
                    color=CORPORATE_COLORS['accent'], alpha=0.85, edgecolor='white', linewidth=2)
    
    ax2.set_ylabel('金额 (¥)', fontproperties=label_font if label_font else None, fontsize=16)
    ax2.set_title('平均收入与利润（带误差棒）', fontproperties=title_font if title_font else None, fontsize=18, fontweight='semibold', pad=15)
    ax2.set_xticks(segment_indices)
    ax2.set_xticklabels(segments, fontproperties=tick_font if tick_font else None, fontsize=14)
    ax2.tick_params(axis='y', labelsize=12)
    ax2.legend(prop=label_font if label_font else {'size': 14}, loc='upper left')
    
    for bars in [bars4, bars5]:
        for bar in bars:
            height = bar.get_height()
            ax2.annotate(f'¥{height:,.0f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 5),
                        textcoords="offset points",
                        ha='center', va='bottom',
                        fontproperties=tick_font if tick_font else None,
                        fontsize=12, fontweight='semibold')
    
    ax3 = axes[1, 0]
    avg_frequencies = segment_summary['avg_purchase_frequency'].tolist()
    std_frequencies = segment_summary['std_purchase_frequency'].tolist()
    
    bars6 = ax3.bar(segment_indices, avg_frequencies, width=0.6,
                    yerr=std_frequencies, capsize=12, error_kw={'elinewidth': 3, 'capthick': 2},
                    color=CORPORATE_COLORS['success'], alpha=0.85, edgecolor='white', linewidth=2)
    
    ax3.set_ylabel('购买频次' if font_name else 'Purchase Frequency', fontproperties=label_font if label_font else None, fontsize=16)
    ax3.set_title('平均购买频次（带误差棒）', fontproperties=title_font if title_font else None, fontsize=18, fontweight='semibold', pad=15)
    ax3.set_xticks(segment_indices)
    ax3.set_xticklabels(segments, fontproperties=tick_font if tick_font else None, fontsize=14)
    ax3.tick_params(axis='y', labelsize=12)
    
    for bar in bars6:
        height = bar.get_height()
        ax3.annotate(f'{height:.1f}次',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontproperties=tick_font if tick_font else None,
                    fontsize=12, fontweight='semibold')
    
    ax4 = axes[1, 1]
    avg_recency = segment_summary['avg_recency_days'].tolist()
    std_recency = segment_summary['std_recency_days'].tolist()
    
    bars7 = ax4.bar(segment_indices, avg_recency, width=0.6,
                    yerr=std_recency, capsize=12, error_kw={'elinewidth': 3, 'capthick': 2},
                    color=CORPORATE_COLORS['warning'], alpha=0.85, edgecolor='white', linewidth=2)
    
    ax4.set_ylabel('天数' if font_name else 'Days', fontproperties=label_font if label_font else None, fontsize=16)
    ax4.set_title('平均最近购买天数（带误差棒）', fontproperties=title_font if title_font else None, fontsize=18, fontweight='semibold', pad=15)
    ax4.set_xticks(segment_indices)
    ax4.set_xticklabels(segments, fontproperties=tick_font if tick_font else None, fontsize=14)
    ax4.tick_params(axis='y', labelsize=12)
    
    for bar in bars7:
        height = bar.get_height()
        ax4.annotate(f'{height:.0f}天',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontproperties=tick_font if tick_font else None,
                    fontsize=12, fontweight='semibold')
    
    high_segment = segment_summary[segment_summary['ltv_segment'] == 'high']
    if len(high_segment) > 0:
        user_pct = high_segment['user_percentage'].iloc[0]
        revenue_pct = high_segment['revenue_percentage'].iloc[0]
        profit_pct = high_segment['profit_percentage'].iloc[0]
        
        annotation_text = f"前{user_pct:.0f}%高价值用户\n贡献{revenue_pct:.0f}%收入\n和{profit_pct:.0f}%利润" if font_name else \
                         f"Top {user_pct:.0f}% High Value Users\nContribute {revenue_pct:.0f}% Revenue\nand {profit_pct:.0f}% Profit"
        
        fig.text(0.72, 0.015, annotation_text,
                fontproperties=annotation_font if annotation_font else None,
                fontsize=16, fontweight='bold', color=CORPORATE_COLORS['danger'],
                bbox=dict(boxstyle='round,pad=0.6', facecolor='#FFF5F5', alpha=0.95, edgecolor=CORPORATE_COLORS['danger'], linewidth=2),
                ha='center', va='bottom')
    
    plt.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.08, wspace=0.25, hspace=0.3)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"  分组柱状图已保存到: {output_path}")
    return output_path

def create_smoothed_pareto_chart(pareto_data, chinese_font, font_name, output_path='rfm_pareto_chart.png'):
    set_plot_style()
    
    if chinese_font:
        plt.rcParams['font.family'] = font_name if font_name else 'sans-serif'
        plt.rcParams['font.sans-serif'] = [font_name] if font_name else []
        plt.rcParams['axes.unicode_minus'] = False
        title_font = chinese_font
        label_font = chinese_font
        tick_font = chinese_font
        annotation_font = chinese_font
    else:
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['axes.unicode_minus'] = False
        title_font = None
        label_font = None
        tick_font = None
        annotation_font = None
    
    fig, ax = plt.subplots(figsize=(16, 9))
    
    sample_step = max(1, len(pareto_data) // 200)
    x = pareto_data['cumulative_users_pct'].iloc[::sample_step].values
    y_revenue = pareto_data['cumulative_revenue_pct'].iloc[::sample_step].values
    y_profit = pareto_data['cumulative_profit_pct'].iloc[::sample_step].values
    
    y_revenue_smoothed = moving_average(y_revenue, window=3)
    y_profit_smoothed = moving_average(y_profit, window=3)
    
    line1, = ax.plot(x, y_revenue_smoothed, color=CORPORATE_COLORS['primary'], 
                     linewidth=6, linestyle='-', alpha=0.95,
                     label='累计收入占比' if font_name else 'Cumulative Revenue %')
    line2, = ax.plot(x, y_profit_smoothed, color=CORPORATE_COLORS['accent'], 
                     linewidth=6, linestyle='-', alpha=0.95,
                     label='累计利润占比' if font_name else 'Cumulative Profit %')
    
    ax.axhline(y=80, color=CORPORATE_COLORS['warning'], linestyle='--', 
               linewidth=3, alpha=0.8, label='80% 参考线' if font_name else '80% Reference')
    
    ax.axvline(x=20, color=CORPORATE_COLORS['danger'], linestyle=':', 
               linewidth=3, alpha=0.9)
    ax.axvline(x=50, color=CORPORATE_COLORS['secondary'], linestyle=':', 
               linewidth=2.5, alpha=0.7)
    
    idx_20 = np.argmin(np.abs(x - 20))
    revenue_at_20 = y_revenue_smoothed[idx_20]
    profit_at_20 = y_profit_smoothed[idx_20]
    
    ax.annotate(f'{revenue_at_20:.0f}%',
                xy=(20, revenue_at_20),
                xytext=(28, revenue_at_20 + 6),
                arrowprops=dict(arrowstyle='->', color=CORPORATE_COLORS['primary'], 
                                lw=4, connectionstyle="arc3,rad=0.2"),
                fontproperties=annotation_font if annotation_font else None,
                fontsize=16, fontweight='bold', color=CORPORATE_COLORS['primary'])
    
    ax.annotate(f'{profit_at_20:.0f}%',
                xy=(20, profit_at_20),
                xytext=(28, profit_at_20 - 10),
                arrowprops=dict(arrowstyle='->', color=CORPORATE_COLORS['accent'], 
                                lw=4, connectionstyle="arc3,rad=-0.2"),
                fontproperties=annotation_font if annotation_font else None,
                fontsize=16, fontweight='bold', color=CORPORATE_COLORS['accent'])
    
    ax.fill_between(x, y_revenue_smoothed, alpha=0.15, color=CORPORATE_COLORS['primary'])
    ax.fill_between(x, y_profit_smoothed, alpha=0.1, color=CORPORATE_COLORS['accent'])
    
    ax.set_xlabel('累计用户占比 (%)', fontproperties=label_font if label_font else None, fontsize=18)
    ax.set_ylabel('累计收入/利润占比 (%)', fontproperties=label_font if label_font else None, fontsize=18)
    
    title_text = 'RFM加权得分帕累托分析 (80/20法则)' if font_name else 'RFM Weighted Score Pareto Analysis (80/20 Rule)'
    ax.set_title(title_text, fontproperties=title_font if title_font else None, 
                 fontsize=22, fontweight='bold', pad=25)
    
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)
    
    ax.set_xticks(np.arange(0, 101, 10))
    ax.set_yticks(np.arange(0, 101, 10))
    
    ax.set_xticklabels(ax.get_xticks().astype(int), fontproperties=tick_font if tick_font else None, fontsize=14)
    ax.set_yticklabels(ax.get_yticks().astype(int), fontproperties=tick_font if tick_font else None, fontsize=14)
    
    ax.grid(True, alpha=0.4, linestyle='--', linewidth=1.5)
    ax.set_axisbelow(True)
    
    ax.legend(handles=[line1, line2], 
              prop=label_font if label_font else {'size': 16}, loc='lower right')
    
    annotation_text = f"前20%用户（按RFM加权得分）\n贡献{revenue_at_20:.0f}%收入和{profit_at_20:.0f}%利润" if font_name else \
                     f"Top 20% Users (by RFM Weighted Score)\nContribute {revenue_at_20:.0f}% Revenue and {profit_at_20:.0f}% Profit"
    
    ax.text(0.98, 0.02, annotation_text,
            transform=ax.transAxes,
            fontproperties=annotation_font if annotation_font else None,
            fontsize=16, fontweight='bold', color='white',
            bbox=dict(boxstyle='round,pad=0.8', facecolor=CORPORATE_COLORS['dark'], alpha=0.95, edgecolor='none'),
            ha='right', va='bottom')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"  帕累托分析图已保存到: {output_path}")
    return output_path, revenue_at_20, profit_at_20

def generate_dynamic_profiles(user_metrics, segment_summary):
    overall_avg_recency = user_metrics['recency_days'].mean()
    overall_avg_frequency = user_metrics['purchase_frequency'].mean()
    overall_avg_revenue = user_metrics['total_revenue'].mean()
    overall_avg_profit = user_metrics['profit'].mean()
    overall_avg_r = user_metrics['r_score'].mean()
    overall_avg_f = user_metrics['f_score'].mean()
    overall_avg_m = user_metrics['m_score'].mean()
    overall_avg_weighted = user_metrics['rfm_weighted_score'].mean()
    
    profiles = {}
    
    for segment in ['low', 'medium', 'high']:
        segment_data = user_metrics[user_metrics['ltv_segment'] == segment]
        segment_stats = segment_summary[segment_summary['ltv_segment'] == segment].iloc[0]
        
        avg_recency = segment_stats['avg_recency_days']
        avg_frequency = segment_stats['avg_purchase_frequency']
        avg_revenue = segment_stats['avg_total_revenue']
        avg_profit = segment_stats['avg_profit']
        avg_weighted = segment_stats['avg_rfm_weighted_score']
        avg_r = segment_stats['avg_r_score']
        avg_f = segment_stats['avg_f_score']
        avg_m = segment_stats['avg_m_score']
        
        recency_compare = "优于整体" if avg_recency < overall_avg_recency else "差于整体"
        frequency_compare = "优于" if avg_frequency > overall_avg_frequency else "差于"
        revenue_compare = "优于" if avg_revenue > overall_avg_revenue else "差于"
        weighted_compare = "高于" if avg_weighted > overall_avg_weighted else "低于"
        
        characteristics = []
        characteristics.append(f"RFM加权得分: {avg_weighted:.2f} ({weighted_compare}整体平均 {overall_avg_weighted:.2f})")
        characteristics.append(f"最近购买: {avg_recency:.0f}天 ({recency_compare}，整体 {overall_avg_recency:.0f}天)")
        characteristics.append(f"购买频次: {avg_frequency:.1f}次 ({frequency_compare}整体，整体 {overall_avg_frequency:.1f}次)")
        characteristics.append(f"平均收入: ¥{avg_revenue:,.0f} ({revenue_compare}整体，整体 ¥{overall_avg_revenue:,.0f})")
        characteristics.append(f"平均利润: ¥{avg_profit:,.0f} (整体 ¥{overall_avg_profit:,.0f})")
        characteristics.append(f"RFM分项得分: R={avg_r:.1f}, F={avg_f:.1f}, M={avg_m:.1f}")
        
        if segment == 'high':
            segment_name = '高价值用户'
            characteristics.append("【定位】核心用户群体，贡献主要收入和利润")
            characteristics.append("【策略】重点维护，提供VIP服务和专属优惠")
        elif segment == 'medium':
            segment_name = '中价值用户'
            characteristics.append("【定位】潜力用户群体，有提升空间")
            characteristics.append("【策略】通过营销活动刺激消费，提升至高价值群体")
        else:
            segment_name = '低价值用户'
            characteristics.append("【定位】休眠或流失风险用户群体")
            characteristics.append("【策略】分析流失原因，进行唤醒营销或减少投入")
        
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
            'avg_rfm_weighted_score': round(avg_weighted, 2),
            'avg_r_score': round(avg_r, 1),
            'avg_f_score': round(avg_f, 1),
            'avg_m_score': round(avg_m, 1),
            'characteristics': characteristics
        }
    
    return profiles, {
        'overall_avg_recency': round(overall_avg_recency, 1),
        'overall_avg_frequency': round(overall_avg_frequency, 1),
        'overall_avg_revenue': round(overall_avg_revenue, 2),
        'overall_avg_profit': round(overall_avg_profit, 2),
        'overall_avg_weighted': round(overall_avg_weighted, 2),
        'overall_avg_r': round(overall_avg_r, 1),
        'overall_avg_f': round(overall_avg_f, 1),
        'overall_avg_m': round(overall_avg_m, 1)
    }

def print_results(user_metrics, segment_summary, profiles, overall_stats, 
                  low_threshold, high_threshold, r_quantiles, f_quantiles, m_quantiles,
                  revenue_at_20, profit_at_20):
    print("=" * 100)
    print("RFM加权得分用户价值分析报告")
    print("=" * 100)
    
    print(f"\n【RFM权重配置】")
    print(f"  - 最近度(R)权重: {R_WEIGHT} (最重要)")
    print(f"  - 频次(F)权重: {F_WEIGHT}")
    print(f"  - 金额(M)权重: {M_WEIGHT}")
    
    print(f"\n【分群阈值（基于RFM加权得分分位数）】")
    print(f"  - 低价值用户: RFM加权得分 < {low_threshold:.2f}")
    print(f"  - 中价值用户: {low_threshold:.2f} <= RFM加权得分 < {high_threshold:.2f}")
    print(f"  - 高价值用户: RFM加权得分 >= {high_threshold:.2f}")
    
    print(f"\n【帕累托关键发现】")
    print(f"  - 前20%用户（按RFM加权得分排序）贡献了 {revenue_at_20:.0f}% 的收入和 {profit_at_20:.0f}% 的利润！")
    
    print(f"\n【RFM打分规则】")
    print(f"  R (最近购买天数，越小越好):")
    print(f"    5分: <= {r_quantiles[0.2]:.0f}天, 4分: <= {r_quantiles[0.4]:.0f}天, 3分: <= {r_quantiles[0.6]:.0f}天, 2分: <= {r_quantiles[0.8]:.0f}天, 1分: > {r_quantiles[0.8]:.0f}天")
    print(f"  F (购买频次，越大越好):")
    print(f"    5分: >= {f_quantiles[0.8]:.0f}次, 4分: >= {f_quantiles[0.6]:.0f}次, 3分: >= {f_quantiles[0.4]:.0f}次, 2分: >= {f_quantiles[0.2]:.0f}次, 1分: < {f_quantiles[0.2]:.0f}次")
    print(f"  M (消费金额，越大越好):")
    print(f"    5分: >= ¥{m_quantiles[0.8]:,.0f}, 4分: >= ¥{m_quantiles[0.6]:,.0f}, 3分: >= ¥{m_quantiles[0.4]:,.0f}, 2分: >= ¥{m_quantiles[0.2]:,.0f}, 1分: < ¥{m_quantiles[0.2]:,.0f}")
    
    print(f"\n【整体用户统计】")
    print(f"  - 总用户数: {len(user_metrics)} 人")
    print(f"  - 总收入: ¥{user_metrics['total_revenue'].sum():,.0f}")
    print(f"  - 总利润: ¥{user_metrics['profit'].sum():,.0f}")
    print(f"  - 平均RFM加权得分: {overall_stats['overall_avg_weighted']:.2f}")
    print(f"  - 平均最近购买天数: {overall_stats['overall_avg_recency']} 天")
    print(f"  - 平均购买频次: {overall_stats['overall_avg_frequency']} 次")
    print(f"  - 平均消费金额: ¥{overall_stats['overall_avg_revenue']:,.0f}")
    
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
        print(f"    - 平均RFM加权得分: {prof['avg_rfm_weighted_score']:.2f}")
        print(f"    - 平均最近购买天数: {prof['avg_recency_days']} 天")
        print(f"    - 平均购买频次: {prof['avg_purchase_frequency']} 次")
        print(f"    - 平均消费金额: ¥{prof['avg_total_revenue']:,.0f}")
        print(f"    - 平均利润: ¥{prof['avg_profit']:,.0f}")
        print(f"  特征描述:")
        for char in prof['characteristics']:
            print(f"    * {char}")
    
    print(f"\n【数据明细保存】")
    user_metrics.to_csv('user_ltv_segments.csv', index=False, encoding='utf-8')
    print("  - 用户RFM分群数据已保存到: user_ltv_segments.csv")
    
    segment_summary.to_csv('segment_summary.csv', index=False, encoding='utf-8')
    print("  - 群体统计摘要已保存到: segment_summary.csv")
    
    print(f"\n【生成的图表】")
    print("  - segment_analysis_chart.png: 分组柱状图（带误差棒）")
    print("  - rfm_pareto_chart.png: RFM加权得分帕累托分析图")

def main():
    print("开始执行RFM加权得分用户价值分析...")
    print("=" * 100)
    
    print(f"\n【配置】")
    print(f"  RFM权重: R={R_WEIGHT}, F={F_WEIGHT}, M={M_WEIGHT}")
    print(f"  分群分位数: {SEGMENT_LOW_THRESHOLD_QUANTILE*100:.0f}% / {SEGMENT_HIGH_THRESHOLD_QUANTILE*100:.0f}%")
    print(f"  配色方案: Viridis风格 + 企业色")
    
    print(f"\n【清理旧图表】")
    clean_old_charts()
    
    print(f"\n【字体配置】")
    chinese_font, font_name = find_renderable_chinese_font()
    
    df = load_data()
    print(f"\n加载订单数据，共 {len(df)} 条记录，日期范围: {df['order_date'].min().strftime('%Y-%m-%d')} 至 {df['order_date'].max().strftime('%Y-%m-%d')}")
    
    user_metrics = calculate_rfm_metrics(df)
    print(f"计算RFM基础指标，共 {len(user_metrics)} 个用户")
    
    user_metrics, r_quantiles, f_quantiles, m_quantiles = calculate_weighted_rfm_scores(user_metrics)
    print(f"完成加权RFM打分 (R={R_WEIGHT}, F={F_WEIGHT}, M={M_WEIGHT})")
    
    user_metrics, low_threshold, high_threshold = segment_users_by_weighted_rfm(user_metrics)
    print(f"完成用户分群（基于RFM加权得分分位数）")
    
    segment_summary = calculate_segment_summary(user_metrics)
    
    print(f"\n【生成图表】")
    chart1_path = create_grouped_bar_chart_with_error_bars(segment_summary, chinese_font, font_name)
    
    pareto_data = calculate_pareto_data(user_metrics)
    chart2_path, revenue_at_20, profit_at_20 = create_smoothed_pareto_chart(pareto_data, chinese_font, font_name)
    
    pareto_data.to_csv('pareto_analysis.csv', index=False, encoding='utf-8')
    
    profiles, overall_stats = generate_dynamic_profiles(user_metrics, segment_summary)
    
    print_results(user_metrics, segment_summary, profiles, overall_stats,
                  low_threshold, high_threshold, r_quantiles, f_quantiles, m_quantiles,
                  revenue_at_20, profit_at_20)
    
    print("\n" + "=" * 100)
    print("RFM分析完成！")
    print("=" * 100)
    
    return user_metrics, segment_summary, profiles, [chart1_path, chart2_path]

if __name__ == "__main__":
    main()
