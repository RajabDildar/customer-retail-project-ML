# Customer Retail Machine Learning project

This project explores a retail customer dataset and compares simple classification models (Logistic Regression, Decision Tree, KNN) using `Quantity` and `UnitPrice` to predict `Country`.

## Features

- Load and inspect the dataset `customer_retail.csv`.
- Preprocess and encode categorical target `Country`.
- Train and evaluate three classifiers: Logistic Regression, Decision Tree, and KNN.
- Display scatter and bar charts to visualize data and model performance.

## Files

- `main.py`: main script that runs data loading, training, evaluation, and plotting.
- `customer_retail.csv`: dataset (expected in the project root).
- `requirements.txt`: pinned Python dependencies.

## Requirements

- Python 3.9+ (3.11 recommended)
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Ensure `customer_retail.csv` is in the project root (same folder as `main.py`).
2. Install dependencies as shown above.
3. Run the script:

```bash
python main.py
```

What to expect:

- The script prints the first rows of the dataset and drops missing values.
- A scatter plot of `Quantity` vs `UnitPrice` will display.
- The script trains three models and prints their accuracies and confusion matrices.
- A bar chart comparing model accuracies will display.

## Notes & Improvements

- The current models use only `Quantity` and `UnitPrice`. Adding more features (e.g., `InvoiceNo`, `CustomerID`, time features) will likely improve performance.
- Consider splitting preprocessing into a separate module and adding a notebook for interactive exploration.
- For reproducible experiments, set seeds and persist model artifacts.
