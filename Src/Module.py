import torch
import numpy as np
import pandas as pd
import copy

class module:
    def __init__(self):
      self.train_state = True
      self._modules = {}
      self.device = torch.device("cpu")

    def load_pretrained_backbone(self, weights):
        with torch.no_grad():
            for (name,param),(t_name,t_param) in zip(self.state_dict().items(), weights.items()):
                if 'classifier' not in t_name:
                    param.copy_(t_param)

    def freeze(self,module):
        for param in module.parameters():
            param.requires_grad = False
            
    def to(self,device):
        modules = self.module_leaf_layers().values()
        self.device = device
        for module in modules:
            module.to(device)

    def train(self,mode = True):
      # traverse recursively over the modules in the tree to set their state
      def module_set_state(module):
        for child_module in module._modules.values():
          module_set_state(child_module)
        module.train_state = mode
      module_set_state(self)

    def __setattr__(self , name , value):
      if isinstance(value , module):
        self.add_module(name,value)
      # you should call the parent method otherwise the attributes will not be saved
      object.__setattr__(self, name, value)

    # propagate the signal through the forward pass
    def __call__(self,X):
          self.out = X
          for layer in self._modules.values():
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
    
    def parameters(self):
        # this function assign each layer weight with a layer index+layer weight
        # 0.W , 0.0.W, 0.0.b for hierachical structure 
        params = []
        def param_discover(module):
            for layer in module._modules.values():
                  param_discover(layer)
              
            if len(module._modules) == 0:
                for param in module.parameters():
                        params.append(param) 
            
        param_discover(self)          
        return params
    
    def named_module(self):
        layers = {}
        def recursive_name(module, prefix = ''):
            for layer_name , layer in module._modules.items():
                recursive_name(layer, f'{prefix}.{layer_name }')
            
            if len(module._modules) == 0:
               layers[module] = prefix
        recursive_name(self, 'model')
        return layers

    def module_leaf_layers(self):
        # this function is used to get all the layers within the model with layer name as a key
        # you can get the layer name from the summary of the model
        layers = {}
        def recursive_layers(module , prefix = ""):
            for layer_name , child_layer in module._modules.items():
                recursive_layers(child_layer , f"{prefix}.{layer_name}")
            if len(module._modules) == 0:
               layers[prefix] = module 
        recursive_layers(self,'model')
        return layers
    
    def summary(self,input_size):
        total_trained_param = 0
        total_param = 0
        summary = pd.DataFrame({'Layer_type':[],'output shape':[],'#parameters':[]})
        X = torch.rand((1,*input_size),device=self.device)
        self.eval()
        def recursive_summary(module , prefix = ""):
            nonlocal X , total_param, total_trained_param
            
            if len(module._modules) == 0:
                with torch.no_grad():
                      X = module(X)
                no_param_trained = int(np.sum([p.numel()  for p in module.parameters() if p.requires_grad]))
                layer_paramters = int(np.sum([p.numel()  for p in module.parameters()]))
                layer_type = prefix + f' ({module.__class__.__name__})'
                dim = ' , '.join([str(X.shape[i]) for i in range(1,len(X.shape))])
                out_shape = '(nan , ' + f'{dim}' +' )'
                summary.loc[len(summary)] = [ layer_type ,out_shape,no_param_trained]
                total_trained_param+= no_param_trained
                total_param += layer_paramters
            else:
                layer_type = prefix + f' ({module.__class__.__name__})'
                summary.loc[len(summary)] = [ layer_type ,' ',' ']
            for name , layer in module._modules.items():
                recursive_summary(layer, f"{prefix}.{name}")
           
            
        recursive_summary(self,'model')
        self.train()
        display(summary)
        print( f"total  number of trained parameters: {total_trained_param}")
        print( f"total  number of parameters: {total_param}")

    def EarlyStopping(self, patience_per):
        self.best_param = {k : v.detach().clone() for k, v in self.state_dict().items()}
        best_val_loss = np.inf
        stop = False
        remaining_period = patience_per
        def early_stopping(current_val_loss):
            # in nested function if i don't set nonlocal identifire berfore the nested variable
            # it will treat them as local ones
            nonlocal best_val_loss, stop, remaining_period
            if current_val_loss < best_val_loss:
                best_val_loss = current_val_loss
                self.best_param = {k : v.detach().clone() for k, v in self.state_dict().items()}
                remaining_period = patience_per
            else:
                remaining_period -= 1
                if remaining_period == 0:
                    stop = True
            return stop, best_val_loss
        return early_stopping
