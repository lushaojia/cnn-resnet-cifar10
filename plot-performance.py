import pandas as pd
import matplotlib.pyplot as plt
import os

# Folder containing the CSV files
folder = "results"

# Filenames for the CSVs
filenames = [
    "small_convnet.csv",
    "small_convnet_augmented.csv",
    "big_convnet.csv",
    "big_convnet_augmented.csv",
    "resnet32_a.csv",
    "resnet32_a_augmented.csv"
]

# Read all CSVs into a dictionary of DataFrames from the 'results' folder
data = {
    fname.replace('.csv', ''): pd.read_csv(os.path.join(folder, fname))
    for fname in filenames
}

# Fill missing values for plotting continuity
for df in data.values():
    df.fillna(method='ffill', inplace=True)

# Assign colors for augmented and unaugmented within individual model plots
aug_colors = {
    'unaugmented': 'tab:blue',
    'augmented': 'tab:orange'
}

# Assign consistent colors to models for combined plots
model_colors = {
    'small_convnet': 'tab:blue',
    'big_convnet': 'tab:green',
    'resnet32_a': 'tab:red'
}

# Function to plot training and testing accuracy for a model and its augmented counterpart
def plot_model_accuracy(model_name):
    plt.figure(figsize=(10, 5))
    for suffix, label, aug_key in [('', 'Unaugmented', 'unaugmented'), ('_augmented', 'Augmented', 'augmented')]:
        key = model_name + suffix
        df = data[key]
        color = aug_colors[aug_key]
        plt.plot(df['Epoch'], df['Train Accuracy'], linestyle='--', color=color, label=f'{label} Train')
        plt.plot(df['Epoch'], df['Test Accuracy'], linestyle='-', color=color, label=f'{label} Test')
    plt.title(f'{model_name} Accuracy (Train & Test)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    filename = f"{model_name}_accuracy_comparison.png"
    plt.savefig(filename)
    plt.close()

# Save plot for each model type (different colors for augmented vs unaugmented)
for model in ['small_convnet', 'big_convnet', 'resnet32_a']:
    plot_model_accuracy(model)

# Save plot for all models in one plot (augmented)
plt.figure(figsize=(10, 5))
for model in ['small_convnet', 'big_convnet', 'resnet32_a']:
    df = data[model + '_augmented']
    color = model_colors[model]
    plt.plot(df['Epoch'], df['Train Accuracy'], linestyle='--', color=color, label=f'{model} Train')
    plt.plot(df['Epoch'], df['Test Accuracy'], linestyle='-', color=color, label=f'{model} Test')
plt.title('Augmented Models: Accuracy (Train & Test)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("all_models_augmented_accuracy.png")
plt.close()

# Save plot for all models in one plot (unaugmented)
plt.figure(figsize=(10, 5))
for model in ['small_convnet', 'big_convnet', 'resnet32_a']:
    df = data[model]
    color = model_colors[model]
    plt.plot(df['Epoch'], df['Train Accuracy'], linestyle='--', color=color, label=f'{model} Train')
    plt.plot(df['Epoch'], df['Test Accuracy'], linestyle='-', color=color, label=f'{model} Test')
plt.title('Unaugmented Models: Accuracy (Train & Test)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("all_models_unaugmented_accuracy.png")
plt.close()

# List saved files
saved_files = [
    f"{model}_accuracy_comparison.png" for model in ['small_convnet', 'big_convnet', 'resnet32_a']
] + ["all_models_augmented_accuracy.png", "all_models_unaugmented_accuracy.png"]

saved_files

# === Side-by-side panel: All models (augmented vs unaugmented) ===
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

# Unaugmented subplot
for model in ['small_convnet', 'big_convnet', 'resnet32_a']:
    df = data[model]
    color = model_colors[model]
    axes[0].plot(df['Epoch'], df['Train Accuracy'], linestyle='--', color=color, label=f'{model} Train')
    axes[0].plot(df['Epoch'], df['Test Accuracy'], linestyle='-', color=color, label=f'{model} Test')
axes[0].set_title('Unaugmented')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

# Augmented subplot
for model in ['small_convnet', 'big_convnet', 'resnet32_a']:
    df = data[model + '_augmented']
    color = model_colors[model]
    axes[1].plot(df['Epoch'], df['Train Accuracy'], linestyle='--', color=color, label=f'{model} Train')
    axes[1].plot(df['Epoch'], df['Test Accuracy'], linestyle='-', color=color, label=f'{model} Test')
axes[1].set_title('Augmented')
axes[1].set_xlabel('Epoch')
axes[1].legend()
axes[1].grid(True)

fig.suptitle('Training and Testing Accuracy: All Models', fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("panel_all_models_accuracy.png")
plt.close()


# === Side-by-side panel: Each model (augmented vs unaugmented) ===
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
titles = ['Small ConvNet', 'Big ConvNet', 'ResNet32']

for i, model in enumerate(['small_convnet', 'big_convnet', 'resnet32_a']):
    for suffix, label, aug_key in [('', 'Unaugmented', 'unaugmented'), ('_augmented', 'Augmented', 'augmented')]:
        key = model + suffix
        df = data[key]
        color = aug_colors[aug_key]
        axes[i].plot(df['Epoch'], df['Train Accuracy'], linestyle='--', color=color, label=f'{label} Train')
        axes[i].plot(df['Epoch'], df['Test Accuracy'], linestyle='-', color=color, label=f'{label} Test')
    axes[i].set_title(titles[i])
    axes[i].set_xlabel('Epoch')
    axes[i].grid(True)
    if i == 0:
        axes[i].set_ylabel('Accuracy')
    if i == 2:
        axes[i].legend(loc='lower right')

fig.suptitle('Training and Testing Accuracy: Augmented vs Unaugmented', fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("panel_per_model_accuracy.png")
plt.close()

# Update saved files
saved_files += ["panel_all_models_accuracy.png", "panel_per_model_accuracy.png"]

