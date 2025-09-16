import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
import seaborn as sns # Importing seaborn for potentially better aesthetics

# --- Task 1: Load and Explore the Dataset ---

print("--- Task 1: Load and Explore the Dataset ---")

try:
    # Load the Iris dataset from sklearn
    iris = load_iris()

    # Create a pandas DataFrame from the dataset
    iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    iris_df['species'] = pd.Categorical(iris.target_names[iris.target])

    # Display the first few rows
    print("First 5 rows of the dataset:")
    print(iris_df.head())

    # Explore the structure of the dataset by checking data types and missing values
    print("\nDataset Info:")
    iris_df.info()

    # Check for missing values
    print("\nMissing values per column:")
    print(iris_df.isnull().sum())

    # Data cleaning: For the Iris dataset, there are no missing values.
    # If there were, you'd handle them here. For example:
    # iris_df.fillna(iris_df.mean(), inplace=True) # Fill with mean
    # iris_df.dropna(inplace=True) # Drop rows with NA

except FileNotFoundError:
    print("Error: The Iris dataset file was not found. Please ensure the dataset is accessible.")
except Exception as e:
    print(f"An unexpected error occurred during data loading and exploration: {e}")

# --- Task 2: Basic Data Analysis ---

print("\n\n--- Task 2: Basic Data Analysis ---")

try:
    # Compute the basic statistics of the numerical columns
    print("Basic Statistics of Numerical Columns:")
    print(iris_df.describe())

    # Perform groupings on a categorical column and compute the mean of a numerical column
    print("\nAverage Sepal Length (cm) by Species:")
    grouped_sepal_length = iris_df.groupby('species')['sepal length (cm)'].mean()
    print(grouped_sepal_length)

    print("\nAverage Petal Width (cm) by Species:")
    grouped_petal_width = iris_df.groupby('species')['petal width (cm)'].mean()
    print(grouped_petal_width)

    # Identify patterns:
    print("\n--- Findings/Observations (Task 2) ---")
    print("The 'setosa' species tends to have shorter and wider petals and sepals compared to 'versicolor' and 'virginica'.")
    print("'Virginica' generally exhibits the largest measurements across sepal and petal lengths.")
    print("The data shows clear distinctions between species based on these features.")

except Exception as e:
    print(f"An error occurred during basic data analysis: {e}")


# --- Task 3: Data Visualization ---

print("\n\n--- Task 3: Data Visualization ---")

# Set a style for plots using seaborn for better aesthetics
sns.set_style("whitegrid")

# --- 3.1 Bar Chart: Average Petal Length by Species ---
print("Creating Bar Chart: Average Petal Length by Species...")
try:
    plt.figure(figsize=(8, 6))
    avg_petal_length = iris_df.groupby('species')['petal length (cm)'].mean()
    avg_petal_length.plot(kind='bar', color=sns.color_palette('viridis', len(avg_petal_length)))
    plt.title('Average Petal Length by Species', fontsize=14)
    plt.xlabel('Species', fontsize=12)
    plt.ylabel('Average Petal Length (cm)', fontsize=12)
    plt.xticks(rotation=0, fontsize=10)
    plt.tight_layout() # Adjust layout to prevent labels overlapping
    plt.show()
    # 
except Exception as e:
    print(f"Error creating bar chart: {e}")


# --- 3.2 Histogram: Distribution of Sepal Width ---
print("Creating Histogram: Distribution of Sepal Width...")
try:
    plt.figure(figsize=(8, 6))
    plt.hist(iris_df['sepal width (cm)'], bins=10, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title('Distribution of Sepal Width (cm)', fontsize=14)
    plt.xlabel('Sepal Width (cm)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(axis='y', alpha=0.75)
    plt.tight_layout()
    plt.show()
    # 
except Exception as e:
    print(f"Error creating histogram: {e}")


# --- 3.3 Scatter Plot: Sepal Length vs. Petal Length ---
print("Creating Scatter Plot: Sepal Length vs. Petal Length...")
try:
    plt.figure(figsize=(10, 8))
    colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
    # Map species to colors
    color_map = iris_df['species'].map(colors)

    scatter = plt.scatter(iris_df['sepal length (cm)'], iris_df['petal length (cm)'],
                          c=color_map, alpha=0.8, s=50) # s is marker size

    # Creating legend handles manually for clarity
    legend_handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=col, label=spec, markersize=10)
                      for spec, col in colors.items()]

    plt.title('Sepal Length vs. Petal Length by Species', fontsize=16)
    plt.xlabel('Sepal Length (cm)', fontsize=12)
    plt.ylabel('Petal Length (cm)', fontsize=12)
    plt.legend(handles=legend_handles, title='Species', loc='upper left', fontsize=10, title_fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()
    # 
except Exception as e:
    print(f"Error creating scatter plot: {e}")


# --- 3.4 Line Chart: Hypothetical Cumulative Sepal Length ---
# This is a demonstration as the dataset is not time-series.
print("Creating Line Chart: Hypothetical Cumulative Sepal Length...")
try:
    # Sorting by sepal length to create a pseudo-trend for demonstration
    sorted_df = iris_df.sort_values('sepal length (cm)')

    plt.figure(figsize=(10, 6))
    sorted_df['sepal length (cm)'].cumsum().plot(kind='line', color='teal')
    plt.title('Hypothetical Cumulative Sepal Length (Sorted)', fontsize=14)
    plt.xlabel('Observation Index (Sorted by Sepal Length)', fontsize=12)
    plt.ylabel('Cumulative Sepal Length (cm)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()
    # 
except Exception as e:
    print(f"Error creating line chart: {e}")

print("\n--- Analysis Complete ---")
print("The visualizations and analysis provide insights into the distinct characteristics of each Iris species.")