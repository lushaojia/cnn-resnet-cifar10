import matplotlib.pyplot as plt
import pandas as pd

models = ['small_convnet', 'big_convnet', 'resnet32_a']
titles = ['Small ConvNet', 'Big ConvNet', 'ResNet32']

# Define plot styles
colors = {
    'unaugmented': 'tab:blue',
    'augmented': 'tab:orange'
}
linestyles = {
    'train': '-',
    'test': '--'
}

plt.figure(figsize=(15, 5))

for idx, model in enumerate(models):
    plt.subplot(1, 3, idx + 1)
    
    for aug in ['unaugmented', 'augmented']:
        suffix = '_augmented' if aug == 'augmented' else ''
        filepath = f'results/{model}{suffix}.csv'
        df = pd.read_csv(filepath)

        # Extract data
        epochs = df['Epoch']
        train_loss = df['Train Loss']
        test_loss = df['Test Loss']

        # Plot training loss
        plt.plot(epochs, train_loss, label=f'{aug.capitalize()} Train', 
                 color=colors[aug], linestyle=linestyles['train'])

        # Plot testing loss (some entries may be missing, so we mask)
        valid_test = df['Test Loss'].notna()
        plt.plot(epochs[valid_test], test_loss[valid_test], label=f'{aug.capitalize()} Test', 
                 color=colors[aug], linestyle=linestyles['test'])

    plt.title(titles[idx])
    plt.xlabel("Epoch")
    if idx == 0:
        plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

plt.suptitle("Training and Testing Losses: Augmented vs. Unaugmented", fontsize=16)

plt.tight_layout()
plt.savefig("loss_curves_by_model.png")
plt.show()
