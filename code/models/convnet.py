import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F

NUM_CLASSES = 10

class ConvNet(nn.Module):
    def __init__(self, num_initial_filters):
        super().__init__()
        self.conv1 = nn.Conv2d(3, num_initial_filters, (3, 3), padding='same')

        num_conv2_filters = num_initial_filters * 2
        self.conv2 = nn.Conv2d(num_initial_filters, num_conv2_filters, (3, 3), padding='same')

        num_conv3_filters = num_conv2_filters * 2
        self.conv3 = nn.Conv2d(num_conv2_filters, num_conv3_filters, (3, 3), padding='same')

        self.fc = nn.Linear(num_conv3_filters, NUM_CLASSES)
        self.global_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        
    
    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, (2,2), stride=2)

        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, (2,2), stride=2)

        x = self.conv3(x)
        x = F.relu(x)
        x = F.max_pool2d(x, (2,2), stride=2)

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
       
        x = self.fc(x)

        return x

    