import torch
import torch.nn as nn

class DeepRPPG(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = nn.Conv1d(3,16,5,padding=2)
        self.conv2 = nn.Conv1d(16,32,5,padding=2)
        self.conv3 = nn.Conv1d(32,1,3,padding=1)

        self.relu = nn.ReLU()

    def forward(self,x):

        x=self.relu(self.conv1(x))
        x=self.relu(self.conv2(x))
        x=self.conv3(x)

        return x