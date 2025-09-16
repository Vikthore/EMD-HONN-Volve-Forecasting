import torch
import torch.nn as nn
import torch.nn.functional as F

def get_activation(name):
    name = (name or 'gelu').lower()
    if name == 'relu': return nn.ReLU()
    if name == 'tanh': return nn.Tanh()
    if name == 'elu': return nn.ELU()
    return nn.GELU()

class HONN(nn.Module):
    def __init__(self, in_dim, out_dim, hidden1=128, hidden2=64, dropout=0.2, activation='gelu'):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.drop = nn.Dropout(dropout)
        self.act = get_activation(activation)
        self.fc1 = nn.Linear(in_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.out = nn.Linear(hidden2, out_dim)

    def forward(self, x):
        h = self.act(self.fc1(self.drop(x)))
        h = self.act(self.fc2(self.drop(h)))
        y = self.out(self.drop(h))
        return y
