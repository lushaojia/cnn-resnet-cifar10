# CIFAR-10 Image Classification with Deep Learning

This project compares the effects of model size and complexity, and data augmentations on the training and performance of convolutional networks on the CIFAR-10 dataset.

## Methods
We investigate the following models:

- **Small ConvNet**: 3-layer convolutional network with 16 initial filters
- **Big ConvNet**: 3-layer convolutional network with 64 initial filters  
- **ResNet32**: 32-layer residual network with skip connections


### ConvNet
The convolutional neural network is implemented in `./code/models/convnet.py`. The model extracts features through 3 convolutional layers where the spatial resolution is halved with each layer and the number of features doubles. Each input feature is convolved with 3x3 kernels, followed by ReLU activation and 2x2 max-pooling with stride 2 (which reduces the spatial resolution). After the convolutional layers, global average pooling is applied to flatten the features into a `1 x num_initial_filters * 2**3` vector, which is then mapped to a `1 x 10` vector through a fully-connected layer. The model outputs raw logits for the 10 classes, with are softmaxed to get a probability distribution over the classes.

## ResNet
[ResNet32](https://arxiv.org/abs/1512.03385) is implemented from scratch in `./code/models/resnet32.py`. The The ResNet32 architecture is split into three stages, each with a distinct number of convolutional filters. At each stage, the number of filters doubles from an initial of 16, and the spatial resolution is halved via stride-2 convolutions. 

Each stage consists of five residual blocks, where each block contains two 3×3 convolutional layers followed by batch normalization and ReLU activations. A skip connection is applied to every block, adding the block’s input to its output.
At stage transitions, the spatial and channel dimensions differ (resolution halved, channel count doubled). The paper describes two approaches to align the input-output dimensions for skip connections in blocks where we transition from one stage to another: 
- Option A (used for CIFAR): Downsample the input using stride-2 and zero-pad along the channel dimension.
- Option B (used for ImageNet): Apply a 1×1 convolution with stride-2 to match both resolution and channel count.
An initial 3×3 convolutional layer precedes the three stages, and a global average pooling layer and fully connected layer follow them as the classification head. This design yields a total depth of 32 layers: 1 initial convolutional layer + (3 stages × 5 blocks × 2 convs per block) + 1 final fully connected layer.

### Training
The training and testing sets were normalized with the mean and standard deviation of the training set. The training data was optionally augmented with horizontal flips and crops. Models were trained with cross-entropy loss and optimized using stochastic gradient descent (SGD) with an initial learning rate of 0.1, momentum of 0.9, and weight decay of 5e-4. The learning rate was decayed to zero over the course of training using a cosine annealing schedule.

## Experiments
For each experiment, training and testing loss and accuracy were recorded across epochs. The 3 models were trained for 100 epochs with and without augmentations on an NVIDIA T4 GPU through Google Cloud Platform.

## Results and Analysis

**Comparison of Performance Across Model Complexity and Sizes**
![Per Model Accuracy Panel](plots/panel_all_models_accuracy.png)
The plots above show the training and testing accuracies of the three types of
models, grouped by whether they were trained on augmented data. We see that
ResNet32 consistently outperformed the big ConvNet, which in turn outperformed
the small ConvNet, regardless of whether the training data was augmented.
However, the performance gaps were relatively consistent across models and
conditions, with no model showing a significant advantage over the others. This
aligns with other empirical findings that (a) models with more parameters can
capture more patterns in the training data and generalize better to unseen data, (b)
the variety of shallow and deep paths enabled by the skip connections in the ResNet
architecture improves its performance over plain convolutional networks.
We also observe that training accuracy approaches 100% for ResNet32 with
augmentation, and for both ResNet32 and the Big ConvNet without
augmentation—suggesting these models may be overfitting to the training data.
Fewer models overfit when augmentations are applied, which makes sense given
that augmentation increases the diversity of the training set. In the augmented
setting, only ResNet32 shows signs of overfitting, further highlighting its capacity to
capture complex patterns even under more challenging, diversified training
conditions.

**Comparison of Performance With and Without Data Augmentation**
![Per Model Accuracy Panel](plots/panel_per_model_accuracy.png)
The plots above show the training and testing accuracies of one of the three
models, separated by the use of training augmentations. Without augmentation, all
models exhibit signs of overfitting. Models with more parameters and complex
architectures—such as the Big ConvNet and ResNet32—show more pronounced
overfitting, with training accuracy reaching 100% in the final quarter of training.
While the Small ConvNet’s training accuracy never quite reaches 100%, it trends
steadily upward even as its testing accuracy plateaus around 77%, indicating it is
also beginning to overfit. Under augmentations, only the training accuracy of
ResNet32 reaches 100% in the last 10 epochs of training.
We also observe that each model achieves higher testing accuracy when trained
with augmentations than without. This is expected, as applying random
augmentations before each training epoch introduces greater variability in image
orientation (via horizontal flips) and object positioning (via random crops), helping
the model better generalize to unseen data.

**Analysis of Loss Curves During Training and Testing**
![Loss Curves](./plots/loss_curves_by_model.png)
The plots above show the training and testing losses of each of the three models,
grouped by whether training augmentations were used. These plots reflect similar
trends as observed in the accuracy plots. Across all three models, the testing loss is
consistently lower when training augmentations were applied than when they were
not, showing that augmentations help improve generalization to unseen data.
Another interesting thing to point out is that the unaugmented testing loss for
ResNet32 shows volatile fluctuations, whereas the augmented testing loss shows
mild fluctuations and stabilizes toward the end of training. This suggests that, for
models with deeper, more complex architectures, parameter updates may be more
stable under training augmentations, which in turn decreases the variability in
model predictions. In addition, the unaugmented training loss declines faster and
plateaus earlier than its augmented counterpart across all three models, which
suggests that the model stops learning new things from the training set earlier.
Overall, these patterns demonstrate the role of training augmentations in promoting
more stable training and better generalization.

---


## Project Structure

```
├── code/
│   ├── main.py              # Trains models
│   ├── run.py               # Runs experiments 
│   └── models/
│       ├── convnet.py       # Implements ConvNet
│       └── resnet32.py      # Implements ResNet32
├── results/                 # Writes training and validation stats
├── plots/                   # of performance metrics
├── plot.py                  # Plots accuracy
├── plot-losses.py           # Plots loss curve
└── requirements.txt         # Python dependencies
```

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd <repo-name>
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running Individual Experiments

Train a specific model with or without data augmentation:

```bash
# Train small ConvNet without augmentation
python -m code.main --model_name small_convnet

# Train ResNet32 with augmentation
python -m code.main --model_name resnet32_a --augmented
```

Available model names: `small_convnet`, `big_convnet`, `resnet32_a`

### Running All Experiments

Run all model configurations automatically:

```bash
python code/run.py
```

### Generating Visualizations

After training, generate plots comparing model performance:

```bash
# Plot accuracy curves
python plot.py

# Plot loss curves
python plot-losses.py
```
