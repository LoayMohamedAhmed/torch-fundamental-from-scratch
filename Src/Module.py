import torch
import numpy as np

class module:
    def __init__(self):
      self.train_state = True
      self._modules = {}

    def train(self,mode = True):
      # traverse recursively over the modules in the tree to set their state
      def module_set_state(module):
        for child_module in module._modules.values():
          module_set_state(child_module)
        module.train_state = mode
      module_set_state(self)

    def __setattr__(self , name , value):
      if isinstance(value , module):
        self.add_modules(name,value)
      # you should call the parent method otherwise the attributes will not be saved
      object.__setattr__(self, name, value)

    # propagate the signal through the forward pass
    def __call__(self,X):
          self.out = X
          for layer in self._modules().values():
              self.out = layer(self.out)
          return self.out 

    def add_module(self, name, value):
      self._modules[name] = value
      
    def eval(self):
      self.train(False)

    def enable_grad(self):
      for p in self.parameters():
        p.requires_grad = True

    def state_dict(self):
          # this function assign each layer weight with a layer index+layer weight
          # 0.W , 0.0.W, 0.0.b for hierachical structure 
          param = {}
          def param_discover(module,prefix = ""):
              layer = None
              for layer_name,layer in module._modules.items():
                    param_discover(layer , f"{prefix}{layer_name}.")
              if layer is None:
                for k, val in module.state_dict().items():
                      param[f"{prefix}{k}"] = val 
                      
          param_discover(self)          
          return param
