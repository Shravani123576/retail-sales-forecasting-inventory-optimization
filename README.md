# 🛒 Retail Sales Forecasting & Inventory Optimization System

## 📌 Project Overview

This project is an end-to-end Retail Analytics and Inventory Optimization system built using Machine Learning and Business Intelligence concepts.

The system analyzes historical retail sales data, predicts future demand using a Random Forest forecasting model, and generates inventory recommendations such as Safety Stock, Reorder Point (ROP), and Recommended Order Quantity.

A Streamlit dashboard provides an interactive interface where users can select individual stores, view demand forecasts, and monitor inventory decisions.

---

# 🎯 Problem Statement

Retail businesses frequently face two major challenges:

### Stockouts

When inventory runs out before customer demand is fulfilled, resulting in:

* Lost sales
* Customer dissatisfaction
* Reduced revenue

### Overstocking

When excess inventory is stored, resulting in:

* Higher storage costs
* Capital blockage
* Product wastage

The objective of this project is to forecast future demand and optimize inventory decisions to maintain the right balance between stock availability and operational efficiency.

---

# 🌍 Industry Relevance

Demand Forecasting and Inventory Optimization are critical functions in:

* Amazon
* Walmart
* D-Mart
* Reliance Retail
* Flipkart
* Target
* Tesco

Modern retailers use forecasting systems to:

* Predict demand
* Manage warehouse inventory
* Plan replenishment
* Avoid stock shortages
* Reduce excess inventory

This project simulates the same business workflow on a smaller scale using historical retail sales data.

---

# 💼 Business Value

The system helps decision-makers answer:

### Demand Questions

* What sales volume is expected next week?
* Which stores are likely to experience higher demand?

### Inventory Questions

* How much safety stock should be maintained?
* When should inventory be reordered?
* How much inventory should be purchased?

### Operational Benefits

* Reduced stockouts
* Better inventory planning
* Improved customer satisfaction
* Lower inventory holding costs
* Data-driven decision making

---

# ⚙️ Technology Stack

### Programming Language

* Python

### Data Processing

* Pandas
* NumPy

### Machine Learning

* Scikit-Learn
* Random Forest Regressor

### Data Visualization

* Matplotlib

### Dashboard

* Streamlit

### Model Persistence

* Joblib

### Version Control

* Git
* GitHub

---

# 🏗️ Solution Architecture

```text
Rossmann Retail Dataset
            │
            ▼
      Data Cleaning
            │
            ▼
  Feature Engineering
            │
            ▼
  Store-wise Lag Features
            │
            ▼
   Random Forest Model
            │
            ▼
    Sales Forecasting
            │
            ▼
 Inventory Optimization
            │
            ▼
    Streamlit Dashboard
```

---

# 📂 Project Structure

```text
Retail-Sales-Forecasting-Inventory-Optimization/

├── app/
│   ├── dashboard.py
│   └── dashboard_v2.py
│
├── data/
│   ├── train.csv
│   ├── processed_sales.csv
│   └── processed_store_sales.csv
│
├── images/
│   ├── actual_vs_predicted.png
│   ├── forecast_chart.png
│   ├── inventory_chart.png
│   └── dashboard_overview.png
│
├── models/
│   ├── sales_forecast.pkl
│   └── store_forecast_v2.pkl
│
├── outputs/
│   ├── predictions.csv
│   ├── future_forecast.csv
│   ├── inventory_recommendations.csv
│   └── store_predictions_v2.csv
│
├── src/
│   ├── feature_engineering.py
│   ├── feature_engineering_v2.py
│   ├── train_model.py
│   ├── train_model_v2.py
│   ├── future_forecast.py
│   ├── store_forecast_next7.py
│   └── inventory_optimization.py
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

# 📊 Dataset Details

### Dataset

Rossmann Store Sales Dataset

### Source

Kaggle Retail Forecasting Dataset

### Key Features

* Store ID
* Date
* Sales
* Customers
* Promotions
* School Holiday
* State Holiday
* Day Of Week

### Dataset Size

* 1,017,195 Records
* 18 Engineered Features

---

# 🔧 Feature Engineering

The following time-series features were created:

### Calendar Features

* Year
* Month
* Week
* Day

### Lag Features

* Lag_1
* Lag_7
* Lag_14

### Rolling Features

* Rolling_7
* Rolling_14

Store-wise lag calculations were implemented using:

```python
groupby("Store")
```

to preserve individual store behavior.

---

# 🤖 Machine Learning Model

### Algorithm

Random Forest Regressor

### Why Random Forest?

* Handles non-linear relationships
* Works well with tabular retail data
* Resistant to overfitting
* Requires minimal feature scaling

### Input Features

* Store Information
* Promotions
* Calendar Features
* Lag Features
* Rolling Statistics

### Output

Predicted Sales Demand

---

# 🚀 Installation

Clone the repository:

```bash
git clone <repository-url>
```

Move into project directory:

```bash
cd Retail-Sales-Forecasting-Inventory-Optimization
```

Create virtual environment:

```bash
python -m venv venv
```

Activate environment:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# ▶️ How To Run

### Step 1

Feature Engineering

```bash
python src/feature_engineering_v2.py
```

### Step 2

Train Model

```bash
python src/train_model_v2.py
```

### Step 3

Generate Forecast

```bash
python src/store_forecast_next7.py
```

### Step 4

Inventory Optimization

```bash
python src/inventory_optimization.py
```

### Step 5

Launch Dashboard

```bash
streamlit run app/dashboard_v2.py
```

---

# 🔄 Simulation Workflow

```text
Historical Sales Data
        │
        ▼
Store-wise Feature Engineering
        │
        ▼
Random Forest Training
        │
        ▼
Next 7-Day Forecast
        │
        ▼
Demand Analysis
        │
        ▼
Safety Stock Calculation
        │
        ▼
Reorder Point Calculation
        │
        ▼
Inventory Recommendation
        │
        ▼
Interactive Dashboard
```

---

# 📈 Results

### Forecasting

* Store-wise demand forecasting implemented
* Next 7-day demand prediction generated

### Inventory Optimization

Generated:

* Safety Stock
* Reorder Point (ROP)
* Recommended Order Quantity

### Example Results

* Average Forecast: 9,403.77
* Safety Stock: 16,256.58
* Reorder Point: 82,082.94
* Recommended Order: 32,083 Units

---

# 📷 Screenshots

## Dashboard Overview

Add screenshot:

```text
images/dashboard_overview.png
```

## Forecast Visualization

Add screenshot:

```text
images/forecast_chart.png
```

## Inventory Recommendation

Add screenshot:

```text
images/inventory_chart.png
```

---

# 🔮 Future Improvements

Potential enhancements:

* Product-wise forecasting
* Multi-store comparison
* Real-time inventory monitoring
* Automated purchase order generation
* Cloud deployment
* Advanced forecasting models (XGBoost, Prophet, LSTM)
* Supplier optimization module
* Alert notification system

---

# 🎓 Learning Outcomes

Through this project, I learned:

### Data Analytics

* Data Cleaning
* Exploratory Data Analysis
* Feature Engineering

### Machine Learning

* Random Forest Regression
* Model Evaluation
* Forecasting Techniques

### Inventory Management

* Safety Stock
* Reorder Point
* Inventory Optimization

### Software Development

* Streamlit Dashboard Development
* GitHub Project Management
* End-to-End ML Pipeline Design

---

# 👩‍💻 Author

**Shravani**

Computer Science & Design Student

Interested in:

* Product Management
* Data Analytics
* Machine Learning
* Business Intelligence

---

⭐ If you found this project useful, consider giving it a star on GitHub.
