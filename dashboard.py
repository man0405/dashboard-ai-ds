import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import os
import warnings
from functools import lru_cache
warnings.filterwarnings('ignore')

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Flight Delay Analysis Dashboard"

# ============== LOAD DATA FROM PARQUET ==============
PARQUET_FILE = 'sample_1m.parquet'
df = None
dataset_stats = {}
DATA_LOADED = False

try:
    print("Loading data from parquet file...")
    df = pd.read_parquet(PARQUET_FILE)

    # Fix column names - map to expected names
    if 'Marketing_Airline_Network' in df.columns and 'Reporting_Airline' not in df.columns:
        df['Reporting_Airline'] = df['Marketing_Airline_Network']

    # Calculate DayOfWeek from FlightDate if not present
    if 'DayOfWeek' not in df.columns and 'FlightDate' in df.columns:
        df['FlightDate'] = pd.to_datetime(df['FlightDate'])
        df['DayOfWeek'] = df['FlightDate'].dt.dayofweek + 1  # 1=Monday, 7=Sunday

    # Calculate basic stats
    dataset_stats = {
        'total_flights': len(df),
        'min_date': f"{int(df['Year'].min())}-{int(df['Month'].min()):02d}",
        'max_date': f"{int(df['Year'].max())}-{int(df['Month'].max()):02d}",
        'n_airlines': df['Reporting_Airline'].nunique() if 'Reporting_Airline' in df.columns else 0,
        'avg_delay': df['ArrDelayMinutes'].mean() if 'ArrDelayMinutes' in df.columns else 0,
        'max_delay': df['ArrDelayMinutes'].max() if 'ArrDelayMinutes' in df.columns else 0,
    }
    DATA_LOADED = True
    print(f"Loaded {len(df):,} flights successfully!")
except Exception as e:
    print(f"Error loading parquet file: {e}")
    DATA_LOADED = False
    df = pd.DataFrame()

# ============== LOAD MODELS ==============
loaded_models = {}
cached_model_data = {}

model_files = {
    'Lasso Regression': 'model weights/lasso_model.pkl',
    'Ridge Regression': 'model weights/ridge_model.pkl',
    'XGBoost': 'model weights/xgb_model.pkl'
}

default_features = ['DepDelayMinutes', 'Distance', 'DayOfWeek', 'CarrierDelay',
                    'WeatherDelay', 'NASDelay', 'SecurityDelay', 'LateAircraftDelay']

for model_name, model_path in model_files.items():
    try:
        with open(model_path, 'rb') as f:
            loaded_obj = pickle.load(f)

            if isinstance(loaded_obj, dict):
                model_data = loaded_obj
            else:
                model_data = {
                    'model': loaded_obj,
                    'feature_cols': default_features,
                    'metrics': {
                        'r2_score': 'N/A',
                        'rmse': 'N/A',
                        'mae': 'N/A',
                        'train_samples': 'N/A',
                        'test_samples': 'N/A'
                    },
                    'model_type': model_name,
                    'model_name': type(loaded_obj).__name__
                }

            loaded_models[model_name] = model_data

    except FileNotFoundError:
        pass
    except Exception as e:
        pass

if loaded_models:
    cached_model_data = list(loaded_models.values())[0]

# ============== CONSTANTS ==============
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

# ============== FIGURE GENERATION FUNCTIONS ==============
# Use sampling for better performance
SAMPLE_SIZE = 50000  # Sample size for scatter plots


def create_delay_distribution():
    """Create ArrDelay distribution histogram"""
    if df is None or 'ArrDelay' not in df.columns:
        return {}

    data = df['ArrDelay'].dropna()
    # Clip to reasonable range for visualization
    data = data.clip(-60, 180)

    fig = px.histogram(data, nbins=50,
                       title='',
                       labels={'value': 'Arrival Delay (minutes)', 'count': 'Frequency'})
    fig.update_layout(showlegend=False, margin=dict(l=40, r=40, t=40, b=40))
    fig.update_traces(marker_color='steelblue')
    return fig


def create_delay_minutes_distribution():
    """Create ArrDelayMinutes distribution histogram"""
    if df is None or 'ArrDelayMinutes' not in df.columns:
        return {}

    data = df['ArrDelayMinutes'].dropna()
    # Clip to reasonable range
    data = data[data <= 180]

    fig = px.histogram(data, nbins=50,
                       title='',
                       labels={'value': 'Arrival Delay Minutes', 'count': 'Frequency'})
    fig.update_layout(showlegend=False, margin=dict(l=40, r=40, t=40, b=40))
    fig.update_traces(marker_color='coral')
    return fig


def create_delay_boxplot():
    """Create box plot for arrival delays"""
    if df is None or 'ArrDelayMinutes' not in df.columns:
        return {}

    data = df['ArrDelayMinutes'].dropna()
    data = data[data <= 200]  # Clip outliers for better visualization

    fig = go.Figure()
    fig.add_trace(go.Box(y=data, name='Arrival Delay',
                  marker_color='steelblue'))
    fig.update_layout(margin=dict(l=40, r=40, t=40, b=40))
    return fig


def create_delay_violin():
    """Create violin plot for arrival delays"""
    if df is None or 'ArrDelayMinutes' not in df.columns:
        return {}

    data = df['ArrDelayMinutes'].dropna()
    data = data[data <= 200]

    fig = go.Figure()
    fig.add_trace(go.Violin(y=data, name='Arrival Delay',
                            box_visible=True, meanline_visible=True,
                            fillcolor='lightseagreen', line_color='darkslategray'))
    fig.update_layout(margin=dict(l=40, r=40, t=40, b=40))
    return fig


def create_correlation_heatmap(main_feature='ArrDelayMinutes'):
    """Create correlation heatmap matrix"""
    if df is None:
        return {}

    numeric_cols = ['ArrDelay', 'ArrDelayMinutes', 'DepDelayMinutes', 'Distance',
                    'CarrierDelay', 'WeatherDelay', 'NASDelay', 'SecurityDelay',
                    'LateAircraftDelay', 'TaxiOut', 'TaxiIn', 'AirTime']

    available_cols = [col for col in numeric_cols if col in df.columns]

    if not available_cols:
        return {}

    # Calculate correlation matrix
    corr_matrix = df[available_cols].corr()

    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.index,
        colorscale='RdBu_r',
        zmid=0,
        zmin=-1,
        zmax=1,
        text=np.round(corr_matrix.values, 2),
        texttemplate='%{text}',
        textfont={"size": 10},
        hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>',
        colorbar=dict(title='Correlation')
    ))

    fig.update_layout(
        title=f'Feature Correlation Matrix',
        xaxis_title='',
        yaxis_title='',
        margin=dict(l=100, r=40, t=60, b=100),
        height=500,
        xaxis=dict(tickangle=45)
    )
    return fig


def create_scatter_plot(feature='DepDelayMinutes'):
    """Create scatter plot for feature vs ArrDelayMinutes"""
    if df is None or feature not in df.columns or 'ArrDelayMinutes' not in df.columns:
        return {}

    # Sample for performance
    sample_df = df[[feature, 'ArrDelayMinutes']].dropna().sample(
        min(SAMPLE_SIZE, len(df)), random_state=42
    )

    # Clip outliers for better visualization
    sample_df = sample_df[sample_df['ArrDelayMinutes'] <= 200]
    if feature in ['DepDelayMinutes', 'CarrierDelay', 'WeatherDelay', 'NASDelay',
                   'SecurityDelay', 'LateAircraftDelay']:
        sample_df = sample_df[sample_df[feature] <= 200]

    fig = px.scatter(sample_df, x=feature, y='ArrDelayMinutes',
                     opacity=0.3,
                     labels={feature: FEATURE_LABELS.get(feature, feature),
                             'ArrDelayMinutes': 'Arrival Delay (min)'})
    fig.update_layout(margin=dict(l=40, r=40, t=40, b=40))
    fig.update_traces(marker=dict(size=4))
    return fig


def create_airline_delay_bar():
    """Create bar chart for average delay by airline"""
    if df is None or 'Reporting_Airline' not in df.columns:
        return {}

    airline_delay = df.groupby('Reporting_Airline')[
        'ArrDelayMinutes'].mean().sort_values(ascending=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=airline_delay.values,
        y=airline_delay.index,
        orientation='h',
        marker_color='steelblue'
    ))
    fig.update_layout(
        xaxis_title='Average Arrival Delay (min)',
        yaxis_title='Airline',
        margin=dict(l=60, r=40, t=40, b=40)
    )
    return fig


def create_airline_delay_box():
    """Create box plot for delay distribution by airline"""
    if df is None or 'Reporting_Airline' not in df.columns:
        return {}

    # Sample for performance
    sample_df = df[['Reporting_Airline', 'ArrDelayMinutes']].dropna()
    sample_df = sample_df[sample_df['ArrDelayMinutes'] <= 200]

    fig = px.box(sample_df, x='Reporting_Airline', y='ArrDelayMinutes',
                 labels={'Reporting_Airline': 'Airline', 'ArrDelayMinutes': 'Arrival Delay (min)'})
    fig.update_layout(margin=dict(l=40, r=40, t=40, b=40))
    return fig


def create_day_delay_bar():
    """Create bar chart for delay by day of week"""
    if df is None or 'DayOfWeek' not in df.columns:
        return {}

    day_delay = df.groupby('DayOfWeek')['ArrDelayMinutes'].mean()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[DAY_NAMES.get(d, d) for d in day_delay.index],
        y=day_delay.values,
        marker_color='coral'
    ))
    fig.update_layout(
        xaxis_title='Day of Week',
        yaxis_title='Average Arrival Delay (min)',
        margin=dict(l=40, r=40, t=40, b=40)
    )
    return fig


def create_month_delay_bar():
    """Create bar chart for delay by month"""
    if df is None or 'Month' not in df.columns:
        return {}

    month_delay = df.groupby('Month')['ArrDelayMinutes'].mean()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[MONTH_NAMES.get(m, m) for m in month_delay.index],
        y=month_delay.values,
        marker_color='mediumseagreen'
    ))
    fig.update_layout(
        xaxis_title='Month',
        yaxis_title='Average Arrival Delay (min)',
        margin=dict(l=40, r=40, t=40, b=40)
    )
    return fig


def create_delay_causes_comparison():
    """Create comparison chart for delay causes"""
    if df is None:
        return {}

    delay_cols = ['CarrierDelay', 'WeatherDelay',
                  'NASDelay', 'SecurityDelay', 'LateAircraftDelay']
    available_cols = [col for col in delay_cols if col in df.columns]

    if not available_cols:
        return {}

    avg_delays = df[available_cols].mean()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[col.replace('Delay', ' Delay') for col in avg_delays.index],
        y=avg_delays.values,
        marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    ))
    fig.update_layout(
        xaxis_title='Delay Cause',
        yaxis_title='Average Delay (min)',
        margin=dict(l=40, r=40, t=40, b=60)
    )
    return fig


# ============== CACHE FOR COMPUTED FIGURES ==============
figure_cache = {}


def get_cached_figure(fig_name, generator_func, *args):
    """Get figure from cache or generate it"""
    cache_key = f"{fig_name}_{args}" if args else fig_name
    if cache_key not in figure_cache:
        figure_cache[cache_key] = generator_func(
            *args) if args else generator_func()
    return figure_cache[cache_key]


# ============== PRE-COMPUTE ALL FIGURES AT STARTUP ==============
if DATA_LOADED:
    print("Pre-computing figures...")
    # Basic distributions
    figure_cache['delay_distribution'] = create_delay_distribution()
    figure_cache['delay_minutes_distribution'] = create_delay_minutes_distribution()
    figure_cache['delay_boxplot'] = create_delay_boxplot()
    figure_cache['delay_violin'] = create_delay_violin()

    # Airline charts
    figure_cache['airline_delay_bar'] = create_airline_delay_bar()
    figure_cache['airline_delay_box'] = create_airline_delay_box()

    # Time analysis
    figure_cache['day_delay_bar'] = create_day_delay_bar()
    figure_cache['month_delay_bar'] = create_month_delay_bar()

    # Delay causes
    figure_cache['delay_causes_comparison'] = create_delay_causes_comparison()

    # Correlation heatmap (full matrix)
    figure_cache['correlation_heatmap'] = create_correlation_heatmap()

    # Scatter plots for common features
    for feat in ['DepDelayMinutes', 'Distance', 'CarrierDelay', 'WeatherDelay']:
        figure_cache[f'scatter_{feat}_(\'{feat}\',)'] = create_scatter_plot(
            feat)

    print("Figures pre-computed!")

# ============== LAYOUT ==============
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("✈️ Flight Delay Analysis Dashboard",
                    className="text-center text-primary mb-4 mt-4"),
            html.P("Analyze flight delays and predict arrival times using machine learning",
                   className="text-center text-muted"),
            html.Hr()
        ])
    ]),
    dbc.Tabs([
        dbc.Tab([
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Predict Departure Delay",
                                    className="card-title"),
                            html.P(
                                "Enter flight details to predict departure delay", className="text-muted"),
                            html.Hr(),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Select Prediction Model:",
                                              className="fw-bold"),
                                    dcc.Dropdown(
                                        id='model-selector-dropdown',
                                        options=[
                                            {'label': name, 'value': name}
                                            for name in loaded_models.keys()
                                        ] if loaded_models else [],
                                        value=list(loaded_models.keys())[
                                            0] if loaded_models else None,
                                        clearable=False,
                                        placeholder="Select a model..."
                                    )
                                ], width=12)
                            ], className="mb-4"),
                            html.Hr(),
                            html.H5("Date & Time Information",
                                    className="mb-3"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Year:"),
                                    dbc.Input(id='input-year', type='number',
                                              value=2018, min=2015, max=2025)
                                ], width=4),
                                dbc.Col([
                                    dbc.Label("Month:"),
                                    dcc.Dropdown(
                                        id='input-month',
                                        options=[
                                            {'label': MONTH_NAMES[i], 'value': i} for i in range(1, 13)],
                                        value=1,
                                        clearable=False
                                    )
                                ], width=4),
                                dbc.Col([
                                    dbc.Label("Day of Month:"),
                                    dbc.Input(
                                        id='input-day-of-month', type='number', value=15, min=1, max=31)
                                ], width=4)
                            ], className="mb-3"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label(
                                        "Scheduled Departure (minutes from midnight):"),
                                    dbc.Input(id='input-dep-time', type='number', value=600, min=0, max=1439,
                                              placeholder="e.g., 600 = 10:00 AM")
                                ], width=6),
                                dbc.Col([
                                    dbc.Label(
                                        "Scheduled Arrival (minutes from midnight):"),
                                    dbc.Input(id='input-arr-time', type='number', value=900, min=0, max=1439,
                                              placeholder="e.g., 900 = 3:00 PM")
                                ], width=6)
                            ], className="mb-3"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label(
                                        "Scheduled Elapsed Time (minutes):"),
                                    dbc.Input(
                                        id='input-elapsed-time', type='number', value=180, min=0, max=1000)
                                ], width=12)
                            ], className="mb-3"),
                            html.H5("Flight Information",
                                    className="mb-3 mt-4"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Airline:"),
                                    dcc.Dropdown(
                                        id='input-airline',
                                        options=[
                                            {'label': 'American Airlines (AA)',
                                             'value': 'AA'},
                                            {'label': 'Alaska Airlines (AS)',
                                             'value': 'AS'},
                                            {'label': 'JetBlue Airways (B6)',
                                             'value': 'B6'},
                                            {'label': 'Delta Air Lines (DL)',
                                             'value': 'DL'},
                                            {'label': 'Frontier Airlines (F9)',
                                             'value': 'F9'},
                                            {'label': 'Allegiant Air (G4)',
                                             'value': 'G4'},
                                            {'label': 'Hawaiian Airlines (HA)',
                                             'value': 'HA'},
                                            {'label': 'Spirit Airlines (NK)',
                                             'value': 'NK'},
                                            {'label': 'United Airlines (UA)',
                                             'value': 'UA'},
                                            {'label': 'Virgin America (VX)',
                                             'value': 'VX'},
                                            {'label': 'Southwest Airlines (WN)', 'value': 'WN'}
                                        ],
                                        value='AA',
                                        clearable=False
                                    )
                                ], width=6),
                                dbc.Col([
                                    dbc.Label("Distance Group (1-11):"),
                                    dbc.Input(id='input-distance-group', type='number', value=5, min=1, max=11,
                                              placeholder="1=0-250mi, 5=1000-1250mi, 11=2500+mi")
                                ], width=6)
                            ], className="mb-3"),
                            html.H5("Known Delay Causes",
                                    className="mb-3 mt-4"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Carrier Delay (min):"),
                                    dbc.Input(id='input-carrier-delay',
                                              type='number', value=0, min=0, max=500)
                                ], width=6),
                                dbc.Col([
                                    dbc.Label("Weather Delay (min):"),
                                    dbc.Input(id='input-weather-delay',
                                              type='number', value=0, min=0, max=500)
                                ], width=6)
                            ], className="mb-3"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("NAS Delay (min):"),
                                    dbc.Input(
                                        id='input-nas-delay', type='number', value=0, min=0, max=500)
                                ], width=4),
                                dbc.Col([
                                    dbc.Label("Security Delay (min):"),
                                    dbc.Input(id='input-security-delay',
                                              type='number', value=0, min=0, max=500)
                                ], width=4),
                                dbc.Col([
                                    dbc.Label("Late Aircraft Delay (min):"),
                                    dbc.Input(id='input-late-aircraft-delay',
                                              type='number', value=0, min=0, max=500)
                                ], width=4)
                            ], className="mb-3"),
                            html.Hr(),
                            dbc.Button("Predict Delay", id='predict-button',
                                       color="success", size="lg", className="w-100 mt-3")
                        ])
                    ], className="mt-3")
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Prediction Results",
                                    className="card-title"),
                            html.Div(id='prediction-output', className="mt-3")
                        ])
                    ], className="mt-3 h-100")
                ], width=6)
            ]),
        ], label="Predict", tab_id="predict"),
        dbc.Tab([
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Dataset Overview",
                                    className="card-title"),
                            html.Div(id='dataset-info')
                        ])
                    ], className="mt-3")
                ], width=12)
            ]),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("ArrDelay Distribution",
                                    className="card-title"),
                            html.P("Includes negative values (early arrivals)",
                                   className="text-muted small"),
                            dcc.Loading(
                                id="loading-delay-dist",
                                type="default",
                                children=[dcc.Graph(id='delay-distribution')]
                            )
                        ])
                    ], className="mt-3")
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("ArrDelayMinutes Distribution",
                                    className="card-title"),
                            html.P("Only positive delay values",
                                   className="text-muted small"),
                            dcc.Loading(
                                id="loading-delay-minutes",
                                type="default",
                                children=[
                                    dcc.Graph(id='delay-minutes-distribution')]
                            )
                        ])
                    ], className="mt-3")
                ], width=6)
            ]),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Arrival Delay Box Plot",
                                    className="card-title"),
                            dcc.Loading(
                                id="loading-boxplot",
                                type="default",
                                children=[dcc.Graph(id='delay-boxplot')]
                            )
                        ])
                    ], className="mt-3")
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Violin Plot of Arrival Delays",
                                    className="card-title"),
                            dcc.Loading(
                                id="loading-violin",
                                type="default",
                                children=[dcc.Graph(id='delay-violin')]
                            )
                        ])
                    ], className="mt-3")
                ], width=6)
            ]),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Feature Correlation Heatmap",
                                    className="card-title"),
                            html.P(
                                "Correlation matrix between all numeric features", className="text-muted small"),
                            dcc.Loading(
                                id="loading-correlation",
                                type="default",
                                children=[dcc.Graph(id='correlation-heatmap')]
                            )
                        ])
                    ], className="mt-3")
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Feature vs Arrival Delay",
                                    className="card-title"),
                            dcc.Dropdown(
                                id='scatter-feature-dropdown',
                                options=[
                                    {'label': FEATURE_LABELS[key],
                                        'value': key}
                                    for key in ['DepDelayMinutes', 'Distance', 'ActualElapsedTime',
                                                'CRSElapsedTime', 'AirTime', 'TaxiOut', 'TaxiIn',
                                                'CarrierDelay', 'WeatherDelay', 'NASDelay',
                                                'SecurityDelay', 'LateAircraftDelay',
                                                'DayOfWeek', 'Month']
                                ],
                                value='DepDelayMinutes',
                                clearable=False,
                                className="mb-3"
                            ),
                            dcc.Loading(
                                id="loading-scatter",
                                type="default",
                                children=[dcc.Graph(id='dep-arr-scatter')]
                            )
                        ])
                    ], className="mt-3")
                ], width=6)
            ]),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Average Delay by Airline",
                                    className="card-title"),
                            dcc.Loading(
                                id="loading-airline-bar",
                                type="default",
                                children=[dcc.Graph(id='airline-delay-bar')]
                            )
                        ])
                    ], className="mt-3")
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Delay Distribution by Airline",
                                    className="card-title"),
                            dcc.Loading(
                                id="loading-airline-box",
                                type="default",
                                children=[dcc.Graph(id='airline-delay-box')]
                            )
                        ])
                    ], className="mt-3")
                ], width=6)
            ]),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Delay by Day of Week",
                                    className="card-title"),
                            dcc.Loading(
                                id="loading-day",
                                type="default",
                                children=[dcc.Graph(id='day-delay-bar')]
                            )
                        ])
                    ], className="mt-3")
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Delay by Month", className="card-title"),
                            dcc.Loading(
                                id="loading-month",
                                type="default",
                                children=[dcc.Graph(id='month-delay-bar')]
                            )
                        ])
                    ], className="mt-3")
                ], width=6)
            ]),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Delay Causes Analysis",
                                    className="card-title"),
                            html.P(
                                "Comparison of delayed vs on-time flights for different delay causes", className="text-muted small"),
                            dcc.Loading(
                                id="loading-causes",
                                type="default",
                                children=[
                                    dcc.Graph(id='delay-causes-comparison')]
                            )
                        ])
                    ], className="mt-3")
                ], width=12)
            ])
        ], label="EDA", tab_id="eda")
    ], id="tabs", active_tab="predict")
], fluid=True, style={'backgroundColor': '#f8f9fa'})

# ============== CALLBACKS ==============


@app.callback(
    [Output('dataset-info', 'children'),
     Output('delay-distribution', 'figure'),
     Output('delay-minutes-distribution', 'figure'),
     Output('delay-boxplot', 'figure'),
     Output('delay-violin', 'figure')],
    Input('tabs', 'active_tab')
)
def update_overview(active_tab):
    if active_tab != 'eda' or not DATA_LOADED:
        return "No data loaded", {}, {}, {}, {}

    info = html.Div([
        dbc.Row([
            dbc.Col([
                html.H5("Total Flights:", className="text-primary"),
                html.H3(f"{dataset_stats['total_flights']:,}")
            ], width=2),
            dbc.Col([
                html.H5("Date Range:", className="text-primary"),
                html.H6(
                    f"{dataset_stats['min_date']} to {dataset_stats['max_date']}")
            ], width=2),
            dbc.Col([
                html.H5("Airlines:", className="text-primary"),
                html.H3(f"{dataset_stats['n_airlines']}")
            ], width=2),
            dbc.Col([
                html.H5("Avg Delay:", className="text-primary"),
                html.H3(f"{dataset_stats['avg_delay']:.1f} min")
            ], width=2),
            dbc.Col([
                html.H5("Max Delay:", className="text-danger"),
                html.H3(f"{dataset_stats['max_delay']:.1f} min")
            ], width=2)
        ])
    ])

    return (
        info,
        get_cached_figure('delay_distribution', create_delay_distribution),
        get_cached_figure('delay_minutes_distribution',
                          create_delay_minutes_distribution),
        get_cached_figure('delay_boxplot', create_delay_boxplot),
        get_cached_figure('delay_violin', create_delay_violin)
    )


@app.callback(
    Output('correlation-heatmap', 'figure'),
    Input('tabs', 'active_tab')
)
def update_correlation(active_tab):
    if active_tab != 'eda' or not DATA_LOADED:
        return {}

    return get_cached_figure('correlation_heatmap', create_correlation_heatmap)


@app.callback(
    Output('dep-arr-scatter', 'figure'),
    [Input('tabs', 'active_tab'),
     Input('scatter-feature-dropdown', 'value')]
)
def update_scatter(active_tab, selected_feature):
    if active_tab != 'eda' or not DATA_LOADED:
        return {}

    return get_cached_figure(f'scatter_{selected_feature}',
                             create_scatter_plot, selected_feature)


@app.callback(
    [Output('airline-delay-bar', 'figure'),
     Output('airline-delay-box', 'figure')],
    Input('tabs', 'active_tab')
)
def update_airlines(active_tab):
    if active_tab != 'eda' or not DATA_LOADED:
        return {}, {}

    return (
        get_cached_figure('airline_delay_bar', create_airline_delay_bar),
        get_cached_figure('airline_delay_box', create_airline_delay_box)
    )


@app.callback(
    [Output('day-delay-bar', 'figure'),
     Output('month-delay-bar', 'figure')],
    Input('tabs', 'active_tab')
)
def update_time_analysis(active_tab):
    if active_tab != 'eda' or not DATA_LOADED:
        return {}, {}

    return (
        get_cached_figure('day_delay_bar', create_day_delay_bar),
        get_cached_figure('month_delay_bar', create_month_delay_bar)
    )


@app.callback(
    Output('delay-causes-comparison', 'figure'),
    Input('tabs', 'active_tab')
)
def update_delay_causes(active_tab):
    if active_tab != 'eda' or not DATA_LOADED:
        return {}

    return get_cached_figure('delay_causes_comparison', create_delay_causes_comparison)


@app.callback(
    Output('prediction-output', 'children'),
    [Input('predict-button', 'n_clicks'),
     Input('model-selector-dropdown', 'value')],
    [State('input-year', 'value'),
     State('input-month', 'value'),
     State('input-day-of-month', 'value'),
     State('input-airline', 'value'),
     State('input-distance-group', 'value'),
     State('input-dep-time', 'value'),
     State('input-arr-time', 'value'),
     State('input-elapsed-time', 'value'),
     State('input-carrier-delay', 'value'),
     State('input-weather-delay', 'value'),
     State('input-nas-delay', 'value'),
     State('input-security-delay', 'value'),
     State('input-late-aircraft-delay', 'value')]
)
def predict_delay(n_clicks, selected_model_name, year, month, day_of_month, airline,
                  distance_group, dep_time, arr_time, elapsed_time,
                  carrier_delay, weather_delay, nas_delay, security_delay, late_aircraft_delay):

    if n_clicks is None:
        if not loaded_models:
            return dbc.Alert("No models available. Please ensure model files are in 'model weights/' directory.",
                             color="warning")

        model_list = []
        for model_name in loaded_models.keys():
            is_selected = model_name == selected_model_name
            model_list.append(
                html.Li([
                    html.Strong(model_name) if is_selected else model_name,
                    " (selected)" if is_selected else ""
                ], className="text-primary" if is_selected else "")
            )

        return dbc.Alert([
            html.H5("Enter flight details and click 'Predict Delay'",
                    className="alert-heading"),
            html.P(
                "The models predict Departure Delay based on flight characteristics."),
            html.Hr(),
            html.H6("Available Models:", className="mb-2"),
            html.Ul(model_list, className="mb-0")
        ], color="info")

    if not selected_model_name or selected_model_name not in loaded_models:
        return dbc.Alert("Please select a valid model!", color="warning")

    model_data = loaded_models[selected_model_name]
    model = model_data.get('model')

    if model is None:
        return dbc.Alert("Model not properly loaded!", color="warning")

    try:
        base_features = [
            year, month, day_of_month, distance_group, elapsed_time,
            carrier_delay, weather_delay, nas_delay, security_delay,
            late_aircraft_delay, dep_time, arr_time
        ]

        airline_codes = ['AS', 'B6', 'DL', 'F9',
                         'G4', 'HA', 'NK', 'UA', 'VX', 'WN']
        airline_features = [1 if code ==
                            airline else 0 for code in airline_codes]

        input_features = base_features + airline_features
        input_data = np.array([input_features])

        if len(input_features) != 22:
            raise ValueError(
                f"Expected 22 features, got {len(input_features)}")

        prediction = model.predict(input_data)[0]

        if prediction < 0:
            status_color, status_text = "success", "On Time / Early"
        elif prediction < 15:
            status_color, status_text = "info", "Minor Delay"
        elif prediction < 45:
            status_color, status_text = "warning", "Moderate Delay"
        else:
            status_color, status_text = "danger", "Significant Delay"

        total_known_delays = carrier_delay + weather_delay + \
            nas_delay + security_delay + late_aircraft_delay

        airline_names = {
            'AA': 'American Airlines', 'AS': 'Alaska Airlines', 'B6': 'JetBlue Airways',
            'DL': 'Delta Air Lines', 'F9': 'Frontier Airlines', 'G4': 'Allegiant Air',
            'HA': 'Hawaiian Airlines', 'NK': 'Spirit Airlines', 'UA': 'United Airlines',
            'VX': 'Virgin America', 'WN': 'Southwest Airlines'
        }

        dep_hours, dep_mins = divmod(dep_time, 60)
        arr_hours, arr_mins = divmod(arr_time, 60)

        return html.Div([
            dbc.Alert([
                html.H5(f"{selected_model_name}", className="text-muted mb-3"),
                html.H3(f"Predicted Departure Delay",
                        className="alert-heading"),
                html.Hr(),
                html.H1(f"{prediction:.1f} minutes",
                        className="text-center my-4"),
                html.H5(f"Status: {status_text}", className="text-center"),
            ], color=status_color),
            dbc.Card([
                dbc.CardBody([
                    html.H6("Flight Summary:", className="card-title"),
                    html.Ul([
                        html.Li(
                            f"Date: {MONTH_NAMES.get(month, month)} {day_of_month}, {year}"),
                        html.Li(
                            f"Airline: {airline_names.get(airline, airline)}"),
                        html.Li(
                            f"Departure Time: {dep_hours:02d}:{dep_mins:02d}"),
                        html.Li(
                            f"Arrival Time: {arr_hours:02d}:{arr_mins:02d}"),
                        html.Li(f"Flight Duration: {elapsed_time} minutes"),
                        html.Li(f"Distance Group: {distance_group}"),
                        html.Li(
                            f"Total Known Delays: {total_known_delays} minutes")
                    ], className="mb-0")
                ])
            ])
        ])
    except Exception as e:
        return dbc.Alert([
            html.H5("Error making prediction", className="alert-heading"),
            html.P(f"Error: {str(e)}"),
            html.Hr(),
            html.P("Please make sure all input values are valid.", className="mb-0")
        ], color="danger")


if __name__ == '__main__':
    app.run(debug=True, port=8050)
