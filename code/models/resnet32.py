import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F

NUM_CLASSES = 10

class ZeroPaddingProjection(nn.Module):
    def __init__(self, projected_num_channels):
        self.projected_num_channels = projected_num_channels
        super().__init__()
    
    def forward(self, x):
        # Halve the size of the feature map x by retaining pixels at a stride of 2
        # and double the number of channels by adding x.shape[1] number of zero feature map.
        # Add half of the zero feature maps to the front, half to the back
        return F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, self.projected_num_channels // 4, self.projected_num_channels // 4), 'constant', 0)
        

class Block(nn.Module):
    def __init__(self, conv1_in_channels: int, conv2_out_channels: int, first_block_of_stage: bool, projection_option='A'):
        super().__init__()
        if first_block_of_stage:
            conv1_stride = 2
        else:
            conv1_stride = 1

        self.conv1 = nn.Conv2d(conv1_in_channels, conv2_out_channels, 3, stride=conv1_stride, padding=1, bias=False)
        conv2_in_channels = conv2_out_channels
        self.conv2 = nn.Conv2d(conv2_in_channels, conv2_out_channels, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(conv2_out_channels)
        self.bn2 = nn.BatchNorm2d(conv2_out_channels)

        if first_block_of_stage:
            if projection_option == 'A':
                self.shortcut = ZeroPaddingProjection(conv2_out_channels)
            elif projection_option == 'B':
                self.shortcut = nn.Sequential(
                    nn.Conv2d(conv1_in_channels, conv2_out_channels, 1, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(conv2_out_channels)
                )
        else:
            self.shortcut = nn.Sequential()
    
    def forward(self, x):
        original = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        # print(f"Shorcut shape: {self.shortcut(original).shape}")
        # print(f"x shape: {x.shape}")
        x += self.shortcut(original)
        x = F.relu(x)
        return x

class ResNet32(nn.Module):
    def __init__(self, projection_option='A'):
        super().__init__()
        self.layer1conv = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.layer1bn =  nn.BatchNorm2d(16)

        num_filters_per_stage = [16, 32, 64]
        n_per_stage = [5, 5, 5]
        stages = []
        for stage, num_blocks, num_filters in zip(range(3), n_per_stage, num_filters_per_stage):
            stage_blocks = []
            if num_filters == 16:
                for i in range(num_blocks):
                    stage_blocks.append(Block(num_filters, num_filters, False, projection_option=projection_option))
            else:
                for i in range(num_blocks):
                    if i == 0:
                        stage_blocks.append(Block(num_filters_per_stage[stage - 1], num_filters, True, projection_option=projection_option))
                    else:
                        stage_blocks.append(Block(num_filters, num_filters, False, projection_option=projection_option))
            stages.append(nn.Sequential(*stage_blocks))
        self.stage1, self.stage2, self.stage3 = stages
        self.classifier = nn.Linear(64, NUM_CLASSES)

        def he_init(m):
            if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight)
        self.apply(he_init)

    def forward(self, x):
        out = F.relu(self.layer1bn(self.layer1conv(x)))
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        out = F.avg_pool2d(out, out.shape[2])
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out