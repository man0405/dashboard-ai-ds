import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Flight Delay Analysis Dashboard"

# ============== LOAD CACHED DATA ==============
dataset_stats = {}
cached_figures = {}
DATA_LOADED = False

try:
    print("⚡ Loading cached data...")

    # Load pre-computed statistics
    with open('cached_stats.pkl', 'rb') as f:
        dataset_stats = pickle.load(f)

    # Load pre-generated figures
    with open('cached_figures.pkl', 'rb') as f:
        cached_figures = pickle.load(f)

    DATA_LOADED = True
    print("✅ Cached data loaded instantly!")
    print(f"   📊 Dataset: {dataset_stats['total_flights']:,} flights")
    print(f"   📈 Figures: {len(cached_figures)} cached")

except FileNotFoundError:
    print("❌ Error: Cached files not found!")
    print("   Please run 'python generate_figures.py' first to generate cached data.")
    DATA_LOADED = False
except Exception as e:
    print(f"❌ Error loading cached data: {e}")
    DATA_LOADED = False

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
    except Exception:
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

# ============== PRE-BUILD EDA CONTENT ==============
# Build dataset info once at startup
if DATA_LOADED:
    dataset_info_content = html.Div([
        dbc.Row([
            dbc.Col([
                html.H5("📌 Total Flights:", className="text-primary"),
                html.H3(f"{dataset_stats['total_flights']:,}")
            ], width=2),
            dbc.Col([
                html.H5("📌 Date Range:", className="text-primary"),
                html.H6(
                    f"{dataset_stats['min_date']} to {dataset_stats['max_date']}")
            ], width=2),
            dbc.Col([
                html.H5("📌 Airlines:", className="text-primary"),
                html.H3(f"{dataset_stats['n_airlines']}")
            ], width=2),
            dbc.Col([
                html.H5("📌 Avg Delay:", className="text-primary"),
                html.H3(f"{dataset_stats['avg_delay']:.1f} min")
            ], width=2),
            dbc.Col([
                html.H5("📌 Max Delay:", className="text-danger"),
                html.H3(f"{dataset_stats['max_delay']:.1f} min")
            ], width=2)
        ])
    ])

    # Get default correlation heatmap
    correlation_heatmaps = cached_figures.get('correlation_heatmaps', {})
    default_correlation = correlation_heatmaps.get(
        'ArrDelayMinutes', cached_figures.get('correlation_heatmap', {}))

    # Get default scatter plot
    scatter_plots = cached_figures.get('scatter_plots', {})
    default_scatter = scatter_plots.get('DepDelayMinutes', {})
else:
    dataset_info_content = html.P(
        "No data loaded. Please run 'python generate_figures.py' first.", className="text-warning")
    default_correlation = {}
    default_scatter = {}

# ============== LAYOUT ==============
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("✈️ Flight Delay Analysis Dashboard",
                    className="text-center text-primary mb-4 mt-4"),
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
                            dataset_info_content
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
                            dcc.Graph(
                                id='delay-distribution',
                                figure=cached_figures.get(
                                    'delay_distribution', {})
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
                            dcc.Graph(
                                id='delay-minutes-distribution',
                                figure=cached_figures.get(
                                    'delay_minutes_distribution', {})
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
                            dcc.Graph(
                                id='delay-boxplot',
                                figure=cached_figures.get('delay_boxplot', {})
                            )
                        ])
                    ], className="mt-3")
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Violin Plot of Arrival Delays",
                                    className="card-title"),
                            dcc.Graph(
                                id='delay-violin',
                                figure=cached_figures.get('delay_violin', {})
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
                            dcc.Graph(
                                id='correlation-heatmap',
                                figure=default_correlation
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
                            dcc.Graph(
                                id='dep-arr-scatter',
                                figure=default_scatter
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
                            dcc.Graph(
                                id='airline-delay-bar',
                                figure=cached_figures.get(
                                    'airline_delay_bar', {})
                            )
                        ])
                    ], className="mt-3")
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Delay Distribution by Airline",
                                    className="card-title"),
                            dcc.Graph(
                                id='airline-delay-box',
                                figure=cached_figures.get(
                                    'airline_delay_box', {})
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
                            dcc.Graph(
                                id='day-delay-bar',
                                figure=cached_figures.get('day_delay_bar', {})
                            )
                        ])
                    ], className="mt-3")
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4("Delay by Month", className="card-title"),
                            dcc.Graph(
                                id='month-delay-bar',
                                figure=cached_figures.get(
                                    'month_delay_bar', {})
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
                            dcc.Graph(
                                id='delay-causes-comparison',
                                figure=cached_figures.get(
                                    'delay_causes_comparison', {})
                            )
                        ])
                    ], className="mt-3")
                ], width=12)
            ])
        ], label="EDA", tab_id="eda")
    ], id="tabs", active_tab="predict")
], fluid=True, style={'backgroundColor': '#f8f9fa'})

# ============== CALLBACKS ==============

# Only scatter plot needs a callback for dropdown interactivity


@app.callback(
    Output('dep-arr-scatter', 'figure'),
    Input('scatter-feature-dropdown', 'value')
)
def update_scatter(selected_feature):
    if not DATA_LOADED:
        return {}

    # Get scatter plot from cache
    scatter_plots = cached_figures.get('scatter_plots', {})
    return scatter_plots.get(selected_feature, {})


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
                html.H3("Predicted Departure Delay",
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
    if not DATA_LOADED:
        print("\nWarning: Cached data not loaded.")
        print("   Please run 'python generate_figures.py' first to generate cached data.")
    print("\n🚀 Starting Flight Delay Analysis Dashboard...")
    print("📍 Access at: http://127.0.0.1:8050")
    print("=" * 60)
    # Use debug=False to avoid hot-reload callback caching issues
    app.run(debug=False, port=8050)
