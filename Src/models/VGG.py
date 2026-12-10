from Src.Conv import Conv2d,Pooling2d
from Src.layers import Linear, BatchNorm2d, BatchNorm,Flatten, ReLU,Dropout
import torch
import numpy as np
from Src.Module import module
from Src.containers import Sequential

class VGG(module):
    def __init__(self, config, device, add_normlayer = True, generator = None, pretrained_weights= None):
        super().__init__()
        self.generator = generator
        self.features = self.make_layers(config , add_normlayer)
        self.GAP = Pooling2d(pool_type='GAP')
        self.classifier = Sequential(
            Linear(in_dim = config[-1], out_dim= 500 ,bias= True, generator= generator),ReLU(),
            #BatchNorm(500),
            #Dropout(0.3),
            Linear(in_dim= 500 ,out_dim= 500 ,bias= True, generator= generator),ReLU(),
            #BatchNorm(500),
            #Dropout(0.3),
            Linear(in_dim = 500 , out_dim= 10,bias= True , generator= generator)
        )
        self.to(device)
        self.enable_grad()
        if pretrained_weights is not None:
            self.load_pretrained_backbone(pretrained_weights)

            
    def make_layers(self, config , batch_norm = False):
        in_channels = 3 
        layers = []
        for layer in config:
            if layer == 'M':
                layers.append(Pooling2d(kernel_size=2,pool_type='MAX',stride=2,padding=0))
            else:
                conv2d = Conv2d(num_filters= layer, filter_size= 3, in_channels= in_channels, padding= 1 , generator= self.generator)
                if batch_norm:
                    layers.extend([conv2d,BatchNorm2d(layer),ReLU()])
                else:
                    layers.extend([conv2d, ReLU()])
                in_channels = layer
        return Sequential(*layers)
    
    def load_pretrained_backbone(self, weights):
        with torch.no_grad():
            for (name,param),(t_name,t_param) in zip(self.state_dict().items(), weights.items()):
                if 'classifier' not in t_name:
                    param.copy_(t_param)
                    print(f"done: {t_name} ---> {name}")