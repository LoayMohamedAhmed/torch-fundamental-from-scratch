from Src.layers import Linear , ReLU, BatchNorm2d, Softmax, Dropout,Flatten,BatchNorm
from Src.Conv import Conv2d, Pooling2d
from Src.containers import Sequential
from Src.Module import module
class LeNet_5(module):
  def __init__(self,device, generator = None):
    super().__init__()
    self.backbone = Sequential(
      Conv2d(num_filters = 32, filter_size = (5,5), in_channels=3,padding = 2, bias=False, generator = generator ),
      BatchNorm2d(32,momentum = 0.999),
      ReLU(),
      Pooling2d(kernel_size = 2 ,pool_type = 'MAX'),
      Conv2d(num_filters = 64, filter_size = (5,5), in_channels=32,padding = 1,bias=False,generator = generator ), 
      BatchNorm2d(64,momentum = 0.999),ReLU(),
      Pooling2d(kernel_size = 2 ,pool_type = 'MAX'),
      Flatten(),
    )
    self.head = Sequential(
      Linear(in_dim= 7*7*64, out_dim =120,generator = generator ),
      BatchNorm(120),ReLU(),
      Linear(in_dim= 120 , out_dim = 84, generator = generator ), 
      BatchNorm(84),ReLU(),
      Linear(in_dim= 84 , out_dim = 10, generator = generator )
    )
    self.to(device)
    self.enable_grad()


