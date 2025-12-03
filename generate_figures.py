"""
Generate and cache all static figures for the dashboard.
Run this script once to pre-compute all visualizations.
The dashboard will then load the cached figures instantly.
"""
import pandas as pd
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("FLIGHT DELAY DASHBOARD - FIGURE GENERATOR")
print("=" * 80)

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================
print("\n📂 Loading data...")
try:
    df_global = pd.read_parquet("sample_1m.parquet")

    # Preprocess data once at startup
    df_global["FlightDate"] = pd.to_datetime(df_global["FlightDate"])

    # Convert time columns to datetime format
    def convert_to_datetime(df, time_cols):
        """Convert time columns (HHMM format) to datetime.time objects"""
        for col in time_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0).astype(
                    float).astype(int).astype(str).str.zfill(4)
                df[col] = df[col].replace('2400', '0000')
                df[col+'_time'] = pd.to_datetime(
                    df[col].str[:2] + ':' + df[col].str[2:],
                    format='%H:%M',
                    errors='coerce'
                ).dt.time
        return df

    time_cols = ['CRSDepTime', 'DepTime', 'WheelsOff',
                 'WheelsOn', 'CRSArrTime', 'ArrTime']
    df_global = convert_to_datetime(df_global, time_cols)

    # Drop rows with invalid time conversions
    time_cols_with_suffix = [c + '_time' for c in time_cols]
    initial_count = len(df_global)
    df_global = df_global.dropna(subset=time_cols_with_suffix)
    filtered_time_count = initial_count - len(df_global)
    if filtered_time_count > 0:
        print(
            f"   Filtered {filtered_time_count:,} rows with invalid time data")

    if 'DayOfWeek' not in df_global.columns:
        df_global['DayOfWeek'] = df_global['FlightDate'].dt.dayofweek + 1
    df_global['Month'] = df_global['FlightDate'].dt.month
    df_global['Year'] = df_global['FlightDate'].dt.year

    if 'ArrDelay' not in df_global.columns and 'ArrDelayMinutes' in df_global.columns:
        df_global['ArrDelay'] = df_global['ArrDelayMinutes']

    # Filter extreme early arrivals
    if 'ArrDelay' in df_global.columns:
        initial_count = len(df_global)
        df_global = df_global[df_global['ArrDelay'] > -60]
        filtered_count = initial_count - len(df_global)
        if filtered_count > 0:
            print(
                f"   Filtered {filtered_count:,} extreme early arrivals (< -60 min)")

    df_sample = df_global
    SAMPLE_SIZE = len(df_global)
    print(
        f"✅ Data loaded: {SAMPLE_SIZE:,} records, {len(df_global.columns)} columns")

    # Pre-calculate numeric columns for correlation
    NUMERIC_COLS = ['ArrDelay', 'ArrDelayMinutes', 'DepDelayMinutes', 'CarrierDelay',
                    'WeatherDelay', 'NASDelay', 'SecurityDelay', 'LateAircraftDelay',
                    'Distance', 'ActualElapsedTime', 'CRSElapsedTime', 'AirTime',
                    'TaxiOut', 'TaxiIn', 'DayOfWeek', 'Month']
    NUMERIC_COLS = [col for col in NUMERIC_COLS if col in df_global.columns]

    DATA_LOADED = True
except Exception as e:
    print(f"❌ Error loading data: {e}")
    exit(1)

# Constants for labels
DAY_NAMES = {1: 'Monday', 2: 'Tuesday', 3: 'Wednesday', 4: 'Thursday',
             5: 'Friday', 6: 'Saturday', 7: 'Sunday'}
MONTH_NAMES = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
               7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'}
FEATURE_LABELS = {
    'DepDelayMinutes': 'Departure Delay (min)',
    'Distance': 'Distance (miles)',
    'ActualElapsedTime': 'Actual Elapsed Time (min)',
    'CRSElapsedTime': 'CRS Elapsed Time (min)',
    'AirTime': 'Air Time (min)',
    'TaxiOut': 'Taxi Out Time (min)',
    'TaxiIn': 'Taxi In Time (min)',
    'CarrierDelay': 'Carrier Delay (min)',
    'WeatherDelay': 'Weather Delay (min)',
    'NASDelay': 'NAS Delay (min)',
    'SecurityDelay': 'Security Delay (min)',
    'LateAircraftDelay': 'Late Aircraft Delay (min)',
    'DayOfWeek': 'Day of Week',
    'Month': 'Month'
}

# ============================================================================
# PRE-CALCULATE STATISTICS
# ============================================================================
print("\n📊 Computing statistics...")

# Dataset info
dataset_stats = {
    'total_flights': len(df_global),
    'min_date': df_global['FlightDate'].min().date(),
    'max_date': df_global['FlightDate'].max().date(),
    'n_airlines': df_global['Marketing_Airline_Network'].nunique(),
    'avg_delay': df_global['ArrDelayMinutes'].mean(),
    'max_delay': df_global['ArrDelayMinutes'].max(),
    'sample_size': SAMPLE_SIZE
}

# Correlation matrix
print("   - Correlation matrices...")
correlation_matrices = {}
for feature in ['ArrDelay', 'ArrDelayMinutes', 'CarrierDelay', 'LateAircraftDelay']:
    if feature in df_global.columns and feature in NUMERIC_COLS:
        correlation_matrices[feature] = df_global[NUMERIC_COLS].corr()[
            feature].sort_values(ascending=False)

# Airline statistics
print("   - Airline statistics...")
airline_avg_delay = df_global.groupby('Marketing_Airline_Network')[
    'ArrDelayMinutes'].mean().sort_values(ascending=False)

# Time-based statistics
print("   - Time-based statistics...")
day_avg_delay = df_global.groupby('DayOfWeek')['ArrDelayMinutes'].mean()
month_avg_delay = df_global.groupby('Month')['ArrDelayMinutes'].mean()

print("✅ Statistics computed")

# ============================================================================
# GENERATE FIGURES
# ============================================================================
print("\n🎨 Generating figures...")
cached_figures = {}

# 1. Distribution plots
print("   1/12 - Distribution plots...")
sample_for_hist = df_sample['ArrDelayMinutes']
sample_for_arrdelay = df_sample['ArrDelay'] if 'ArrDelay' in df_sample.columns else sample_for_hist

fig_dist = go.Figure()
fig_dist.add_trace(go.Histogram(
    x=sample_for_arrdelay,
    nbinsx=100,
    marker_color='#636EFA',
    name='ArrDelay'
))
fig_dist.update_layout(
    title=f'Distribution of Arrival Delay - ArrDelay (Sample of {len(sample_for_arrdelay):,})',
    xaxis_title='Arrival Delay (minutes, includes early arrivals)',
    yaxis_title='Count',
    showlegend=False,
    height=400,
    template='plotly_white'
)
cached_figures['delay_distribution'] = fig_dist

fig_dist_minutes = go.Figure()
fig_dist_minutes.add_trace(go.Histogram(
    x=sample_for_hist,
    nbinsx=100,
    marker_color='#EF553B',
    name='ArrDelayMinutes'
))
fig_dist_minutes.update_layout(
    title=f'Distribution of Arrival Delay Minutes (Sample of {len(sample_for_hist):,})',
    xaxis_title='Arrival Delay (minutes, positive only)',
    yaxis_title='Count',
    showlegend=False,
    height=400,
    template='plotly_white'
)
cached_figures['delay_minutes_distribution'] = fig_dist_minutes

# 2. Box and Violin plots
print("   2/12 - Box and Violin plots...")
fig_box = go.Figure()
fig_box.add_trace(go.Box(
    x=sample_for_hist,
    name='Arrival Delay',
    marker_color='#00CC96',
    boxmean='sd'
))
fig_box.update_layout(
    xaxis_title='Delay (minutes)',
    height=400,
    template='plotly_white'
)
cached_figures['delay_boxplot'] = fig_box

fig_violin = go.Figure()
fig_violin.add_trace(go.Violin(
    x=sample_for_hist,
    name='ArrDelayMinutes',
    box_visible=True,
    meanline_visible=True,
    fillcolor='#AB63FA',
    opacity=0.6,
    line_color='#6C3483'
))
fig_violin.update_layout(
    title='Violin Plot of ArrDelayMinutes (density + box plot)',
    xaxis_title='Arrival Delay (minutes)',
    height=400,
    template='plotly_white',
    showlegend=False
)
cached_figures['delay_violin'] = fig_violin

# 3. Correlation heatmaps
print("   3/12 - Correlation heatmaps...")
correlation_figures = {}
feature_label_map = {
    'ArrDelay': 'Arrival Delay',
    'ArrDelayMinutes': 'Arrival Delay Minutes',
    'CarrierDelay': 'Carrier Delay',
    'LateAircraftDelay': 'Late Aircraft Delay'
}

for feature, corr_data in correlation_matrices.items():
    fig = go.Figure(data=go.Heatmap(
        z=corr_data.values.reshape(-1, 1),
        x=[feature_label_map.get(feature, feature)],
        y=corr_data.index,
        colorscale='RdBu_r',
        zmid=0,
        text=corr_data.values.reshape(-1, 1),
        texttemplate='%{text:.3f}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))
    fig.update_layout(
        title=f'Correlation with {feature_label_map.get(feature, feature)}',
        height=600,
        xaxis_title='',
        yaxis_title='Features',
        template='plotly_white'
    )
    correlation_figures[feature] = fig

cached_figures['correlation_heatmaps'] = correlation_figures

# 4. Scatter plots for each feature
print("   4/12 - Scatter plots...")
scatter_figures = {}
for feature in ['DepDelayMinutes', 'Distance', 'ActualElapsedTime',
                'CRSElapsedTime', 'AirTime', 'TaxiOut', 'TaxiIn',
                'CarrierDelay', 'WeatherDelay', 'NASDelay',
                'SecurityDelay', 'LateAircraftDelay', 'DayOfWeek', 'Month']:
    if feature in df_sample.columns:
        x_label = FEATURE_LABELS.get(feature, feature)
        fig = px.scatter(
            df_sample,
            x=feature,
            y='ArrDelayMinutes',
            opacity=0.3,
            trendline='ols',
            labels={feature: x_label,
                    'ArrDelayMinutes': 'Arrival Delay (min)'},
            title=f'{x_label} vs Arrival Delay (Sample of {SAMPLE_SIZE:,})',
            template='plotly_white'
        )
        fig.update_layout(height=500)
        scatter_figures[feature] = fig

cached_figures['scatter_plots'] = scatter_figures

# 5. Airline delay bar chart
print("   5/12 - Airline delay bar chart...")
airline_df = pd.DataFrame({
    'Airline': airline_avg_delay.index,
    'Delay': airline_avg_delay.values
})
fig_bar = px.bar(
    airline_df,
    x='Airline',
    y='Delay',
    labels={'Delay': 'Average Delay (minutes)'},
    title='Average Arrival Delay by Airline',
    color='Delay',
    color_continuous_scale='RdYlGn_r',
    template='plotly_white'
)
fig_bar.update_layout(showlegend=False, xaxis_tickangle=-45, height=400)
cached_figures['airline_delay_bar'] = fig_bar

# 6. Airline boxplot
print("   6/12 - Airline delay boxplot...")
fig_box_airline = px.box(
    df_sample,
    x='Marketing_Airline_Network',
    y='ArrDelay',
    labels={'Marketing_Airline_Network': 'Airline',
            'ArrDelay': 'Arrival Delay (minutes)'},
    title=f'Delay Distribution by Airline (Sample of {SAMPLE_SIZE:,})',
    color='Marketing_Airline_Network',
    template='plotly_white'
)
fig_box_airline.update_layout(
    showlegend=False, xaxis_tickangle=-45, height=400)
fig_box_airline.update_yaxes(range=[-50, 200])
cached_figures['airline_delay_box'] = fig_box_airline

# 7. Day of week analysis
print("   7/12 - Day of week analysis...")
day_df = pd.DataFrame({
    'Day': [DAY_NAMES[d] for d in day_avg_delay.index],
    'Delay': day_avg_delay.values
})
fig_day = px.bar(
    day_df,
    x='Day',
    y='Delay',
    labels={'Delay': 'Average Delay (minutes)'},
    title='Average Delay by Day of Week',
    color='Delay',
    color_continuous_scale='Viridis',
    template='plotly_white'
)
fig_day.update_layout(height=400, showlegend=False)
cached_figures['day_delay_bar'] = fig_day

# 8. Month analysis
print("   8/12 - Month analysis...")
month_df = pd.DataFrame({
    'Month': [MONTH_NAMES.get(m, str(m)) for m in month_avg_delay.index],
    'Delay': month_avg_delay.values
})
fig_month = px.bar(
    month_df,
    x='Month',
    y='Delay',
    labels={'Delay': 'Average Delay (minutes)'},
    title='Average Delay by Month',
    color='Delay',
    color_continuous_scale='Plasma',
    template='plotly_white'
)
fig_month.update_layout(height=400, showlegend=False)
cached_figures['month_delay_bar'] = fig_month

# 9. Delay causes comparison
print("   9/12 - Delay causes comparison...")
df_causes = df_global.copy()
df_causes['FlightStatus'] = df_causes['ArrDelayMinutes'].apply(
    lambda x: 'delayed' if x > 0 else 'on time')

delay_causes = {
    'Total flights': None,
    'Weather': 'WeatherDelay',
    'Air system issue': 'NASDelay',
    'Airline issue': 'CarrierDelay',
    'Security issue': 'SecurityDelay',
    'Late aircraft arrival': 'LateAircraftDelay'
}

fig_causes = make_subplots(
    rows=2, cols=3,
    subplot_titles=list(delay_causes.keys()),
    specs=[[{'type': 'bar'}, {'type': 'bar'}, {'type': 'bar'}],
           [{'type': 'bar'}, {'type': 'bar'}, {'type': 'bar'}]]
)

colors = {'delayed': '#4C78A8', 'on time': '#72B7B2'}
row_col_positions = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]

for idx, (cause_name, cause_col) in enumerate(delay_causes.items()):
    row, col = row_col_positions[idx]

    if cause_name == 'Total flights':
        status_counts = df_causes['FlightStatus'].value_counts()
    else:
        df_cause = df_causes[df_causes[cause_col] >
                             0] if cause_col in df_causes.columns else pd.DataFrame()
        if len(df_cause) == 0:
            continue
        status_counts = df_cause['FlightStatus'].value_counts()

    for status in ['delayed', 'on time']:
        count = status_counts.get(status, 0)
        fig_causes.add_trace(
            go.Bar(
                x=[status],
                y=[count],
                name=status,
                marker_color=colors[status],
                showlegend=(idx == 0),
                text=[f'{count:,.0f}'],
                textposition='outside'
            ),
            row=row, col=col
        )

fig_causes.update_xaxes(title_text="Flight Status", row=2, col=2)
fig_causes.update_yaxes(title_text="Number of flights", row=1, col=1)
fig_causes.update_yaxes(title_text="Number of flights", row=2, col=1)
fig_causes.update_layout(
    height=700,
    title_text="Flights delayed versus on time",
    template='plotly_white',
    showlegend=True,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    )
)
cached_figures['delay_causes_comparison'] = fig_causes

print("✅ All figures generated")

# ============================================================================
# SAVE TO FILES
# ============================================================================
print("\n💾 Saving cached data...")

# Save dataset stats
with open('cached_stats.pkl', 'wb') as f:
    pickle.dump(dataset_stats, f)
print("   ✓ Dataset statistics saved to 'cached_stats.pkl'")

# Save figures
with open('cached_figures.pkl', 'wb') as f:
    pickle.dump(cached_figures, f)
print("   ✓ Figures saved to 'cached_figures.pkl'")

# Calculate file sizes
stats_size = os.path.getsize('cached_stats.pkl') / 1024 / 1024
figures_size = os.path.getsize('cached_figures.pkl') / 1024 / 1024

print("\n" + "=" * 80)
print("✅ GENERATION COMPLETE!")
print("=" * 80)
print(f"📊 Total flights processed: {dataset_stats['total_flights']:,}")
print(
    f"📈 Total figures generated: {len(cached_figures) + len(scatter_figures) + len(correlation_figures)}")
print("💾 Cache size:")
print(f"   - Statistics: {stats_size:.2f} MB")
print(f"   - Figures: {figures_size:.2f} MB")
print(f"   - Total: {stats_size + figures_size:.2f} MB")
print("\n📝 Note: Place your pre-trained model as 'cached_model.pkl'")
print("🚀 Dashboard will load instantly using cached data!")
print("=" * 80)
