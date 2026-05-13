import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 11

def get_output_dir():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(project_root, 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def save_plot(fig, filename):
    filepath = os.path.join(get_output_dir(), filename)
    fig.savefig(filepath, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"   Saved: {filename}")

def plot_approval_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Loan Approval Distribution', fontsize=16, fontweight='bold')
    counts = df['loan_status'].value_counts()
    labels = ['Approved', 'Rejected'] if 'Approved' in counts.index else counts.index
    colors = ['#2ecc71', '#e74c3c']
    axes[0].pie(counts, labels=labels, colors=colors, explode=(0.05, 0.05),
                autopct='%1.1f%%', shadow=True, startangle=90)
    axes[0].set_title('Approval Rate')
    bars = axes[1].bar(labels, counts.values, color=colors, edgecolor='white')
    axes[1].set_title('Approval Count')
    axes[1].set_ylabel('Number of Applications')
    for bar, val in zip(bars, counts.values):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                     str(val), ha='center', fontweight='bold')
    plt.tight_layout()
    save_plot(fig, '01_approval_distribution.png')

def plot_cibil_vs_approval(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('CIBIL Score Analysis', fontsize=16, fontweight='bold')
    
    sns.boxplot(x='loan_status', y='cibil_score', data=df, ax=axes[0], palette={'Approved': '#2ecc71', 'Rejected': '#e74c3c'})
    axes[0].set_title('CIBIL Score vs Loan Status')
    
    approved = df[df['loan_status'] == 'Approved']['cibil_score']
    rejected = df[df['loan_status'] == 'Rejected']['cibil_score']
    axes[1].hist(approved, bins=20, alpha=0.6, color='#2ecc71', label='Approved')
    axes[1].hist(rejected, bins=20, alpha=0.6, color='#e74c3c', label='Rejected')
    axes[1].set_title('CIBIL Score Distribution by Status')
    axes[1].legend()
    plt.tight_layout()
    save_plot(fig, '02_cibil_vs_approval.png')

def plot_income_and_loan(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Financial Assessment (₹)', fontsize=16, fontweight='bold')
    
    # Convert to Lakhs for easier viewing
    df_lakhs = df.copy()
    df_lakhs['income_lakhs'] = df_lakhs['income_annum'] / 100000
    df_lakhs['loan_lakhs'] = df_lakhs['loan_amount'] / 100000
    
    sns.boxplot(x='loan_status', y='income_lakhs', data=df_lakhs, ax=axes[0], palette={'Approved': '#2ecc71', 'Rejected': '#e74c3c'})
    axes[0].set_title('Annual Income (Lakhs) vs Status')
    
    sns.boxplot(x='loan_status', y='loan_lakhs', data=df_lakhs, ax=axes[1], palette={'Approved': '#2ecc71', 'Rejected': '#e74c3c'})
    axes[1].set_title('Loan Amount (Lakhs) vs Status')
    
    plt.tight_layout()
    save_plot(fig, '03_income_and_loan.png')

def plot_assets_analysis(df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Asset Valuation Analysis (₹ Lakhs)', fontsize=16, fontweight='bold')
    
    assets = ['residential_assets_value', 'commercial_assets_value', 'luxury_assets_value', 'bank_asset_value']
    titles = ['Residential Assets', 'Commercial Assets', 'Luxury Assets', 'Bank Assets']
    
    for i, (asset, title) in enumerate(zip(assets, titles)):
        row, col = i // 2, i % 2
        df_temp = df.copy()
        df_temp[asset] = df_temp[asset] / 100000 # Convert to Lakhs
        sns.boxplot(x='loan_status', y=asset, data=df_temp, ax=axes[row][col], palette={'Approved': '#2ecc71', 'Rejected': '#e74c3c'})
        axes[row][col].set_title(title)
        
    plt.tight_layout()
    save_plot(fig, '04_assets_analysis.png')

def plot_categorical_features(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Demographic Factors', fontsize=16, fontweight='bold')
    
    # Education
    ct1 = pd.crosstab(df['education'], df['loan_status'], normalize='index') * 100
    ct1.plot(kind='bar', stacked=True, ax=axes[0], color=['#2ecc71', '#e74c3c'], edgecolor='white')
    axes[0].set_title('Approval Rate by Education')
    axes[0].set_ylabel('Percentage (%)')
    
    # Employment
    ct2 = pd.crosstab(df['self_employed'], df['loan_status'], normalize='index') * 100
    ct2.plot(kind='bar', stacked=True, ax=axes[1], color=['#2ecc71', '#e74c3c'], edgecolor='white')
    axes[1].set_title('Approval Rate by Employment Status')
    
    plt.tight_layout()
    save_plot(fig, '05_categorical_features.png')

def plot_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(12, 10))
    df_enc = df.copy()
    
    # Encode categorical
    maps = {'education': {'Graduate': 1, 'Not Graduate': 0},
            'self_employed': {'Yes': 1, 'No': 0},
            'loan_status': {'Approved': 1, 'Rejected': 0}}
            
    for col, m in maps.items():
        if col in df_enc.columns:
            df_enc[col] = df_enc[col].map(m)
            
    numeric_df = df_enc.select_dtypes(include=[np.number])
    if 'loan_id' in numeric_df.columns:
        numeric_df = numeric_df.drop('loan_id', axis=1)
        
    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
                center=0, square=True, linewidths=0.5, ax=ax, annot_kws={"size": 8})
    
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_plot(fig, '06_correlation_heatmap.png')

def run_full_eda(filepath=None):
    """Run the complete EDA pipeline."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data_preprocessing import load_data

    print("=" * 60)
    print("  EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)
    df = load_data(filepath)
    print(f"\n   Generating Visualizations...\n")
    
    plot_approval_distribution(df)
    plot_cibil_vs_approval(df)
    plot_income_and_loan(df)
    plot_assets_analysis(df)
    plot_categorical_features(df)
    plot_correlation_heatmap(df)
    
    print(f"\n   All 6 plots saved to: {get_output_dir()}")
    print("=" * 60)

if __name__ == "__main__":
    run_full_eda()