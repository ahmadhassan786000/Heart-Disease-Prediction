from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def create_eda_charts(df, output_dir="charts"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    sns.set_context("talk")

    # Histogram for target variable
    plt.figure(figsize=(8, 5))
    sns.histplot(df["math_score"], bins=20, kde=True)
    plt.title("Distribution of Math Scores")
    plt.xlabel("Math Score")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path / "math_score_histogram.png")
    plt.close()

    # Boxplot for study time vs math score
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="weekly_self_study_hours", y="math_score")
    plt.title("Math Score by Weekly Study Hours")
    plt.xlabel("Weekly Study Hours")
    plt.ylabel("Math Score")
    plt.tight_layout()
    plt.savefig(output_path / "study_hours_boxplot.png")
    plt.close()

    # Scatter plot for attendance vs math score
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="absence_days", y="math_score")
    plt.title("Attendance vs Math Score")
    plt.xlabel("Absence Days")
    plt.ylabel("Math Score")
    plt.tight_layout()
    plt.savefig(output_path / "attendance_scatter.png")
    plt.close()

    # Correlation heatmap for numeric columns
    numeric_columns = [col for col in df.select_dtypes(include=["number"]).columns if col != "math_score"]
    plt.figure(figsize=(10, 8))
    corr = df[["math_score", *numeric_columns]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path / "correlation_heatmap.png")
    plt.close()

    return output_path
