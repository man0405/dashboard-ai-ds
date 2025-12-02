# Flight Delay Analysis Dashboard

An interactive dashboard for analyzing flight delays and predicting arrival times using machine learning.

## 🚀 Quick Start

### 1. Generate Cached Figures (Run Once)

Before running the dashboard for the first time, generate the cached figures:

```bash
python generate_figures.py
```

**This will:**

- Load and process 1M flight records
- Generate 29 static visualizations
- Save them to `cached_figures.pkl` (~605 MB)
- Save dataset statistics to `cached_stats.pkl`

⏱️ **Takes:** ~2-3 minutes (one-time setup)

### 2. Run the Dashboard

```bash
python app.py
```

**The dashboard will:**

- Load cached figures **instantly** (< 1 second!)
- Start the web server at http://127.0.0.1:8050
- Load data only for model training (lazy loading)

⏱️ **Startup time:** < 2 seconds 🚀

## 📊 Performance Comparison

| Metric                 | Before Optimization   | After Optimization | Improvement         |
| ---------------------- | --------------------- | ------------------ | ------------------- |
| **Initial Load**       | ~30 seconds           | ~2 seconds         | **15x faster**      |
| **Tab Switch**         | 5-10 seconds          | < 0.1 seconds      | **50-100x faster**  |
| **Memory Usage**       | ~500 MB               | ~1.1 GB            | +600 MB (worth it!) |
| **EDA Responsiveness** | Regenerates each time | Instant from cache | **∞x faster**       |

## 🎯 Features

### 📊 **Tab 1: Exploratory Data Analysis (EDA)**

- Dataset overview with key statistics
- Distribution plots (histograms, box plots, violin plots)
- Correlation analysis with interactive heatmaps
- Feature scatter plots with trend lines
- Airline performance analysis
- Temporal patterns (day of week, month)
- Delay causes breakdown

### 🤖 **Tab 2: Model Analysis**

- Train ML models (Linear Regression, Random Forest, Gradient Boosting)
- Adjustable test/train split
- Performance metrics (R², RMSE, MAE)
- Actual vs Predicted visualization
- Feature importance analysis
- Residual plot analysis

### 🔮 **Tab 3: Predict**

- Interactive flight delay prediction
- Input flight parameters
- Real-time prediction with trained model
- Visual feedback on delay severity

## 🗂️ Project Structure

```
dashboard/
├── app.py                    # Main dashboard app (loads cached data)
├── generate_figures.py       # Pre-generates all visualizations
├── cached_figures.pkl        # Cached Plotly figures (~605 MB)
├── cached_stats.pkl          # Cached statistics (~0.01 MB)
├── sample_1m.parquet         # Flight data (1M records)
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🔄 When to Regenerate Figures

You need to run `generate_figures.py` again if:

1. **Data changes:** You update `sample_1m.parquet`
2. **Visualization changes:** You modify figure generation logic
3. **First time setup:** Initial installation
4. **Cache corruption:** If cached files get corrupted

Otherwise, the dashboard will load instantly using cached data! ⚡

## 💡 How It Works

### Traditional Approach (Slow)

```
User opens dashboard
  → Load 1M records
  → Process data
  → Generate 29 figures on-the-fly
  → Display dashboard
  ⏱️ Total: 30+ seconds

User switches tab
  → Regenerate figures
  ⏱️ Total: 5-10 seconds per tab
```

### Optimized Approach (Fast)

```
[One-time setup]
python generate_figures.py
  → Generate all figures once
  → Save to disk
  ⏱️ Total: 2-3 minutes (once)

[Every dashboard start]
User opens dashboard
  → Load cached figures (pickle)
  → Display immediately
  ⏱️ Total: < 2 seconds

User switches tab
  → Return cached figure from memory
  ⏱️ Total: < 0.1 seconds
```

## 🛠️ Technical Details

### Caching Strategy

1. **Static Figures** (pre-computed):

   - Histograms, box plots, violin plots
   - Airline analysis charts
   - Time-based analysis (day/month)
   - Delay causes comparison
   - Correlation heatmaps (4 variants)
   - Scatter plots (14 variants)

2. **Dynamic Content** (computed on-demand):
   - Model training and evaluation
   - Real-time predictions
   - Model performance visualizations

### Why This Works

- **EDA visualizations don't change** unless data changes
- Loading pre-computed figures from disk is 50-100x faster than regenerating
- Modern machines have plenty of RAM for ~600 MB cache
- Trade-off: Disk space for incredible speed improvement

## 📦 Requirements

```bash
dash
dash-bootstrap-components
pandas
numpy
plotly
scikit-learn
pyarrow  # for parquet support
```

Install with:

```bash
pip install -r requirements.txt
```

## 🎓 Use Cases

- **Development:** Fast iteration while building features
- **Presentations:** Instant dashboard load for demos
- **Production:** Quick response times for end users
- **Analysis:** Seamless exploration without wait times

## ⚠️ Disk Space

- `sample_1m.parquet`: ~100 MB
- `cached_figures.pkl`: ~605 MB
- `cached_stats.pkl`: < 1 MB
- **Total:** ~706 MB

Make sure you have sufficient disk space before generating cache.

## 🔧 Troubleshooting

### "FileNotFoundError: cached_figures.pkl"

**Solution:** Run `python generate_figures.py` first

### "Dashboard loads slowly"

**Check:** Are cached files present? Run `ls -lh cached_*.pkl`

### "Figures look outdated"

**Solution:** Regenerate with `python generate_figures.py`

### "Out of memory"

**Solution:** The cache is ~600 MB. Close other applications or reduce dataset size.

## 📈 Future Improvements

- [ ] Compress cached figures (reduce from 605 MB)
- [ ] Incremental cache updates
- [ ] Cache versioning
- [ ] Automatic cache invalidation on data change
- [ ] Cloud storage for shared cache

## 👨‍💻 Author

AI & Data Science Course Project

---

**Enjoy your blazing-fast dashboard! ⚡🚀**
