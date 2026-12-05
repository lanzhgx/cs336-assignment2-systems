import torch

# s = torch.tensor(0,dtype=torch.float32)
# for i in range(1000):
#     s += torch.tensor(0.01,dtype=torch.float32)
# print(s)

# s = torch.tensor(0,dtype=torch.float16)
# for i in range(1000):
#     s += torch.tensor(0.01,dtype=torch.float16)
# print(s)

# s = torch.tensor(0,dtype=torch.float32)
# for i in range(1000):
#     s += torch.tensor(0.01,dtype=torch.float16)
# print(s)

# s = torch.tensor(0,dtype=torch.float32)
# for i in range(1000):
#     x = torch.tensor(0.01,dtype=torch.float16)
#     s += x.type(torch.float32)
# print(s)

import torch.nn as nn
class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        print("1", x.dtype)
        x = self.relu(self.fc1(x))
        print("2", x.dtype)
        x = self.ln(x)
        print("3", x.dtype)
        x = self.fc2(x)
        print("4", x.dtype)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", device)
model = ToyModel(100, 50).to(device=device, dtype=torch.float32)
x = torch.ones((100, 100), device=device, dtype=torch.float32)
targets = torch.zeros(x.size(0), device=device, dtype=torch.long)

with torch.autocast(device_type=device.type, dtype=torch.float16):
    for name, param in model.named_parameters():
        print(name, param.dtype, param.shape)
    logits = model(x)
    loss = nn.functional.cross_entropy(logits, targets)
    print("loss dtype", loss.dtype)

loss.backward()
for name, param in model.named_parameters():
    print(name, "gradient dtype", param.grad.dtype)
