import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

def get_summary_table(df):
    total_cells = df.size
    total_missing = df.isnull().sum().sum()
    duplicate_rows = df.duplicated().sum()
    
    stats = {
        "Number of variables": [df.shape[1]],
        "Number of observations": [df.shape[0]],
        "Missing cells": [total_missing],
        "Missing cells (%)": [round((total_missing / total_cells) * 100, 1)],
        "Duplicate rows": [duplicate_rows],
        "Duplicate rows (%)": [round((duplicate_rows / df.shape[0]) * 100, 1)],
    }
    
    stats_df = pd.DataFrame(stats, index=["Dataset Statistics"]).transpose()
    
    return stats_df

# Visualization functions for missing values
def plot_missing_values_bar(df):
    """
    Creates a bar chart showing the number of missing values per variable with value labels.
    Returns: Matplotlib figure or None if no missing values.
    """
    missing_counts = df.isnull().sum()
    missing_counts = missing_counts[missing_counts > 0]
    if missing_counts.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    missing_counts.plot(kind='bar', ax=ax)
    ax.set_title('Number of Missing Values per Variable', fontsize=12)
    ax.set_xlabel('Variables', fontsize=10)
    ax.set_ylabel('Number of Missing Values', fontsize=10)
    ax.tick_params(axis='x', rotation=45, labelright=True, labelsize=9)
    max_height = missing_counts.max()
    ax.set_ylim(0, max_height * 1.1)
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}',
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=9)
    plt.tight_layout(pad=1.0)
    plt.close(fig)
    return fig


def plot_missing_values_matrix(df):
    """
    Creates a matrix representation of missing values for all rows.
    Returns: Matplotlib figure or None if no missing values.
    """
    if df.isnull().sum().sum() == 0:
        return None

    num_rows = df.shape[0]
    height = min(12, max(6, num_rows * 0.008))  # Scale with rows, capped at 12
    fig, ax = plt.subplots(figsize=(8, height))

    # Create binary matrix for missing values
    im = ax.imshow(df.isnull(), cmap='binary', aspect='auto', interpolation='nearest')

    # Set labels and title
    ax.set_title('Missing Values Matrix', fontsize=12, pad=10)
    ax.set_xlabel('Variables', fontsize=10)
    ax.set_ylabel('Observations', fontsize=10)

    # Set x-axis ticks and labels
    ax.set_xticks(np.arange(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=45, ha='right', fontsize=9)

    # Set y-axis ticks
    tick_step = max(1, num_rows // 10)  # Show ~10 ticks
    ax.set_yticks(np.arange(0, num_rows, tick_step))
    ax.set_yticklabels(np.arange(0, num_rows, tick_step), fontsize=9)

    # Add colorbar
    plt.colorbar(im, ax=ax, shrink=0.8, ticks=[0, 1])

    plt.tight_layout()
    plt.close(fig)
    return fig