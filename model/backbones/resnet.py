import math

import torch
from torch import nn
from model.layers.UnlearnLoRALinear import Conv2d_ResNet
import loralib as lora
def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x, tgt_ind=None):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class Bottleneck_LoRA(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck_LoRA, self).__init__()
        self.conv1 = lora.Conv2d(inplanes, planes, kernel_size=1, bias=False, r=4)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = lora.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False, r=4)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = lora.Conv2d(planes, planes * 4, kernel_size=1, bias=False, r=4)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class SequentialWithTgt(nn.Sequential):
    def forward(self, x, tgt_ind=None):
        for module in self:
            try:
                x = module(x, tgt_ind=tgt_ind)
            except TypeError:
                # 普通模块不用 tgt_ind
                x = module(x)
        return x


class Bottleneck_DualLoRA(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, r=4, downsample=None):
        super(Bottleneck_DualLoRA, self).__init__()
        self.conv1 = Conv2d_ResNet(inplanes, planes, kernel_size=1, bias=False, r=r)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = Conv2d_ResNet(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False, r=r)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = Conv2d_ResNet(planes, planes * 4, kernel_size=1, bias=False, r=r)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x, tgt_ind=None):
        residual = x

        out = self.conv1(x, tgt_ind=tgt_ind)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out, tgt_ind=tgt_ind)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out, tgt_ind=tgt_ind)
        out = self.bn3(out)

        if self.downsample is not None:
            # residual = self.downsample(x)
            residual = self.downsample(x, tgt_ind=tgt_ind)
        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(self, cfg, last_stride=2, block=Bottleneck, block_lora=Bottleneck_LoRA, block_dual_lora=Bottleneck_DualLoRA, layers=[3, 4, 6, 3], r=4, ema=False):
        self.inplanes = 64
        self.r = r
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        # self.relu = nn.ReLU(inplace=True)   # add missed relu
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=None, padding=0)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        if ema:
            self.layer4 = self._make_layer(block, 512, layers[3], stride=last_stride)
        else:
            if cfg.MODEL.DUAL_LORA:
                self.layer4 = self._make_layer_dual_lora(block_dual_lora, 512, layers[3], stride=last_stride, r=self.r)
            else:
                self.layer4 = self._make_layer_lora(block_lora, 512, layers[3], stride=last_stride, r=self.r)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def _make_layer_lora(self, block, planes, blocks, stride=1, r=4):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                lora.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False, r=4),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    # def _make_layer_lora(self, block, planes, blocks, stride=1):
    #     downsample = None
    #     if stride != 1 or self.inplanes != planes * block.expansion:
    #         downsample = nn.Sequential(
    #             Conv2d_Resnet(self.inplanes, planes * block.expansion,
    #                       kernel_size=1, r=self.r, stride=stride, bias=False),
    #             nn.BatchNorm2d(planes * block.expansion),
    #         )
    #
    #     layers = []
    #     layers.append(block(self.inplanes, planes, stride, downsample))
    #     self.inplanes = planes * block.expansion
    #     for i in range(1, blocks):
    #         layers.append(block(self.inplanes, planes))
    #
    #     return nn.Sequential(*layers)

    # === _make_layer_lora ===
    def _make_layer_dual_lora(self, block, planes, blocks, stride=1, r=4):
        # downsample 也支持 tgt_ind
        self.r = r
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = SequentialWithTgt(
                Conv2d_ResNet(self.inplanes, planes * block.expansion,
                              kernel_size=1, stride=stride, bias=False, r=self.r),
                nn.BatchNorm2d(planes * block.expansion)
            )

        layers = []
        # 第一个 block 带 stride 和 downsample
        layers.append(block(self.inplanes, planes, stride, self.r, downsample))
        self.inplanes = planes * block.expansion

        # 后续 block
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, r=self.r))

        return SequentialWithTgt(*layers)

    def forward(self, x, tgt_ind=None):
        x = self.conv1(x)
        x = self.bn1(x)
        # x = self.relu(x)    # add missed relu
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        # 遍历 layer4 中的每个 block，传 tgt_ind
        for block in self.layer4:
            DUAL_LORA = False
            if DUAL_LORA:
                x = block(x, tgt_ind)
            else:
                x = block(x)
        # x = self.layer4(x, tgt_ind)

        return x

    # def load_param(self, model_path):
    #     param_dict = torch.load(model_path)
    #     for i in param_dict:
    #         if 'fc' in i:
    #             continue
    #         self.state_dict()[i].copy_(param_dict[i])

    def load_param(self, model_path):
        param_dict = torch.load(model_path)
        model_dict = self.state_dict()

        for k, v in param_dict.items():
            if 'fc' in k:
                continue
            if k in model_dict and model_dict[k].shape == v.shape:
                model_dict[k].copy_(v)

        print('Loaded pretrained model (partially) from {}'.format(model_path))

    def random_init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()