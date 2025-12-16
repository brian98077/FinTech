import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# 1. Data Collection
# ---------------------------------------------------------
print("Fetching data from Yahoo Finance...")

# High Volatility: IONQ (Quantum), RKLB (Space), SOFI (FinTech)
# Low Volatility: KO (Coca-Cola), JNJ (Johnson & Johnson), DUK (Duke Energy)
tickers = ['IONQ', 'RKLB', 'SOFI', 'KO', 'JNJ', 'DUK']

# Download historical data for the last 5 years
data = yf.download(tickers, period='5y', auto_adjust=False)

# Extract Adjusted Close prices
adj_close = data['Adj Close']

# Drop any missing data to ensure consistency
adj_close = adj_close.dropna()

print(f"Data download complete. Shape: {adj_close.shape}")

# ---------------------------------------------------------
# 2. Data Processing & Volatility Calculation
# ---------------------------------------------------------

# Calculate Daily Returns (Percentage Change)
daily_returns = adj_close.pct_change().dropna()

# Calculate Daily Volatility (Standard Deviation of Daily Returns)
daily_volatility = daily_returns.std()

# Calculate Annualized Volatility
# Assume 252 trading days in a year
annualized_volatility = daily_volatility * np.sqrt(252)

# Create a summary DataFrame for display
volatility_summary = pd.DataFrame({
    'Daily Volatility': daily_volatility,
    'Annualized Volatility': annualized_volatility,
    'Type': ['High Vol' if t in ['IONQ', 'RKLB', 'SOFI'] else 'Low Vol' for t in daily_volatility.index]
}).sort_values(by='Annualized Volatility', ascending=False)

print("\n--- Volatility Summary Table ---")
print(volatility_summary)

# ---------------------------------------------------------
# 3. Visualization
# ---------------------------------------------------------
# Set the visual style
sns.set_theme(style="whitegrid")

# Figure 1: Normalized Stock Price History (Comparative Performance)
plt.figure(figsize=(14, 7))
# Normalize prices to start at 100 for better comparison
normalized_price = (adj_close / adj_close.iloc[0])
for col in normalized_price.columns:
    # Use dashed lines for Low Volatility, solid for High Volatility to distinguish
    linestyle = '--' if col in ['KO', 'JNJ', 'DUK'] else '-'
    linewidth = 2 if col in ['KO', 'JNJ', 'DUK'] else 1.5
    plt.plot(normalized_price.index, normalized_price[col], label=col, linestyle=linestyle, linewidth=linewidth)

plt.title('5-Year Stock Price Performance (Normalized to 1)', fontsize=16)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Normalized Price', fontsize=12)
plt.legend(title='Ticker')
plt.tight_layout()
plt.show()

# Figure 2: Daily Returns over Time
fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# High Volatility Group
for ticker in ['IONQ', 'RKLB', 'SOFI']:
    axes[0].plot(daily_returns.index, daily_returns[ticker], label=ticker, alpha=0.7)
axes[0].set_title('Daily Returns: High Volatility Group', fontsize=14)
axes[0].set_ylabel('Daily Return (%)')
axes[0].legend(loc='upper right')

# Low Volatility Group (Same Y-axis scale for comparison is usually unfair, 
# but here we want to highlight the massive difference in magnitude)
for ticker in ['KO', 'JNJ', 'DUK']:
    axes[1].plot(daily_returns.index, daily_returns[ticker], label=ticker, alpha=0.8)
axes[1].set_title('Daily Returns: Low Volatility Group', fontsize=14)
axes[1].set_ylabel('Daily Return (%)')
axes[1].set_xlabel('Date')
axes[1].legend(loc='upper right')

# Set the same y-limits to visually prove the difference in risk
# Or let them auto-scale if the difference is too massive (comment out next line to auto-scale)
# axes[1].set_ylim(axes[0].get_ylim()) 

plt.tight_layout()
plt.show()

# Figure 3: Annualized Volatility Comparison Bar Chart
plt.figure(figsize=(10, 6))
colors = ['red' if x == 'High Vol' else 'blue' for x in volatility_summary['Type']]
sns.barplot(x=volatility_summary.index, y=volatility_summary['Annualized Volatility'], hue=volatility_summary['Type'], palette={'High Vol': '#ff9999', 'Low Vol': '#66b3ff'})
plt.title('Annualized Volatility Comparison', fontsize=16)
plt.ylabel('Volatility (Standard Deviation)', fontsize=12)
plt.xlabel('Ticker', fontsize=12)
plt.tight_layout()
plt.show()

# Figure 4: Correlation Matrix
order_1 = ['SOFI', 'RKLB', 'IONQ', 'KO', 'JNJ', 'DUK']
order_2 = ['DUK', 'JNJ', 'KO', 'IONQ', 'RKLB', 'SOFI']
corr_matrix = daily_returns.corr()
corr_matrix_reordered = corr_matrix.loc[order_1, order_2]

plt.figure(figsize=(9, 7))
sns.heatmap(corr_matrix_reordered,
            annot=True,
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            fmt=".2f",
            linewidths=.5,
            annot_kws={"size": 12})

plt.title('Stock Correlation Matrix (Grouped by Volatility Type)', fontsize=16, pad=20)
plt.xticks(fontsize=12, rotation=45) # Rotate x-labels for better fit
plt.yticks(fontsize=12, rotation=0)
plt.tight_layout()
plt.show()