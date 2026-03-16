from torch import nn
import torch

class CNN(nn.Module):
    def __init__(self, filters, output_size):

        super().__init__()
        self.blocks = nn.ModuleList()
        self.filters = filters
        self.output_size = output_size
        in_channels = 3

        for filter in self.filters:

            self.blocks.append(nn.ModuleDict({
                #Residual connection 
                'residual': nn.Conv2d(in_channels=in_channels, out_channels=filter, kernel_size=3, stride=2, padding=1),
                
                #Main path - 3x3 conv, batchnorm, activation
                'conv1': nn.Conv2d(in_channels=in_channels, out_channels=filter, kernel_size=3, stride=2, padding=1),
                'bn1': nn.BatchNorm2d(filter),
                'activation1': nn.SiLU(),
                
                #Refine with 1x1 conv
                'conv2': nn.Conv2d(in_channels=filter, out_channels=filter, kernel_size=1, stride=1, padding=0),
                'bn2': nn.BatchNorm2d(filter),
                'activation2': nn.SiLU(),

                'conv3': nn.Conv2d(in_channels=filter, out_channels=filter, kernel_size=1, stride=1, padding=0),
                'bn3': nn.BatchNorm2d(filter),

                #Avg pooling with stride 2 to downsample
                'pool': nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
                
                }))
            
            in_channels = filter

        self.fc = nn.Linear(in_channels, output_size)

    def forward(self, x):
        for block in self.blocks:
            residual = block['residual'](x)
            x = block['conv1'](x)
            x = block['bn1'](x)
            x = block['activation1'](x)

            x = block['conv2'](x)
            x = block['bn2'](x)
            x = block['activation2'](x)

            x = block['conv3'](x)
            x = block['bn3'](x)

            x = x + residual
            x = block['pool'](x)

        x = x.mean(dim=[2,3]) #Global average pooling
        output = self.fc(x)
        return output
    

class STLModel(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size= output_size
        self.default_filters = [16,32,64,128]
        self.scene_cnn = CNN(
            filters=self.default_filters,
            output_size=self.output_size
        )
        self.product_cnn = CNN(
            filters = self.default_filters,
            output_size=self.output_size
        )

    def get_scene_embedding(self, scene):
        return self.scene_cnn(scene)
    
    def get_product_embedding(self, product):
        return self.product_cnn(product)
    
    def forward(self, scene, pos_product, neg_product):
        scene_embedding = self.get_scene_embedding(scene)
        
        pos_product_embedding = self.get_product_embedding(pos_product)
        pos_score = (scene_embedding * pos_product_embedding).sum(dim=-1)

        neg_product_embedding = self.get_product_embedding(neg_product)
        neg_score = (scene_embedding * neg_product_embedding).sum(dim=-1)
        return pos_score, neg_score, scene_embedding, pos_product_embedding, neg_product_embedding
