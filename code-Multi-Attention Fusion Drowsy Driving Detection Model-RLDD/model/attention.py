import numpy as np
import torch
from torch import nn
from torch.nn import init
import torch.nn.functional as F

class Mlp(nn.Module):
    """
    MLP as used in Vision Transformer, MLP-Mixer and related networks
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
class PositionwiseFeedForward(nn.Module):
    ''' A two-feed-forward-layer module '''

    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_in, d_hid) # position-wise
        self.w_2 = nn.Linear(d_hid, d_in) # position-wise
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        residual = x
        
        x = self.w_2(F.relu(self.w_1(x)))
        x = self.dropout(x)
        # add & norm
        x += residual

        x = self.layer_norm(x)

        return x

class ScaledDotProductAttention(nn.Module):
    '''
    Scaled dot-product attention
    '''

    def __init__(self, d_model, d_k, d_v, h,dropout=.1):
        '''
        :param d_model: Output dimensionality of the model
        :param d_k: Dimensionality of queries and keys
        :param d_v: Dimensionality of values
        :param h: Number of heads
        '''
        super(ScaledDotProductAttention, self).__init__()
        self.fc_q = nn.Linear(d_model, h * d_k)
        self.fc_k = nn.Linear(d_model, h * d_k)
        self.fc_v = nn.Linear(d_model, h * d_v)
        self.fc_o = nn.Linear(h * d_v, d_model)
        self.dropout=nn.Dropout(dropout)

        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.h = h

        self.init_weights()


    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, queries, keys, values, attention_mask=None, attention_weights=None):
        '''
        Computes
        :param queries: Queries (b_s, nq, d_model)
        :param keys: Keys (b_s, nk, d_model)
        :param values: Values (b_s, nk, d_model)
        :param attention_mask: Mask over attention values (b_s, h, nq, nk). True indicates masking.
        :param attention_weights: Multiplicative weights for attention values (b_s, h, nq, nk).
        :return:
        '''
        b_s, nq = queries.shape[:2]
        nk = keys.shape[1]

        q = self.fc_q(queries).view(b_s, nq, self.h, self.d_k).permute(0, 2, 1, 3)  # (b_s, h, nq, d_k)
        k = self.fc_k(keys).view(b_s, nk, self.h, self.d_k).permute(0, 2, 3, 1)  # (b_s, h, d_k, nk)
        v = self.fc_v(values).view(b_s, nk, self.h, self.d_v).permute(0, 2, 1, 3)  # (b_s, h, nk, d_v)

        att = torch.matmul(q, k) / np.sqrt(self.d_k)  # (b_s, h, nq, nk)
        if attention_weights is not None:
            att = att * attention_weights
        if attention_mask is not None:
            att = att.masked_fill(attention_mask, -np.inf)
        att = torch.softmax(att, -1)
        att=self.dropout(att)

        out = torch.matmul(att, v).permute(0, 2, 1, 3).contiguous().view(b_s, nq, self.h * self.d_v)  # (b_s, nq, h*d_v)
        out = self.fc_o(out)  # (b_s, nq, d_model)
        return out
    

class Encoder(nn.Module):
    def __init__(self,embeding_size,num_head,drop):
        super(Encoder,self).__init__()
        self.attention = ScaledDotProductAttention(d_model=embeding_size,d_k=embeding_size,d_v=embeding_size,h=num_head)
        self.mlp1 = Mlp(in_features=embeding_size,drop=drop)
        self.mlp2 = Mlp(in_features=embeding_size,drop=drop)
        self.norm1 = nn.LayerNorm(embeding_size)
        self.norm2 = nn.LayerNorm(embeding_size)
        self.norm3 = nn.LayerNorm(embeding_size)
        self.gelu = nn.GELU()
        
    def forward(self,object,feature_path):
        object_out = self.norm1(self.attention(object,feature_path,feature_path) + object)
        object_out = self.norm2(self.mlp1(object_out) + object_out)
        object_out = self.norm3(self.mlp1(object_out) + object_out)
        object_out = self.gelu(object_out)
        return object_out
    
class Decoder(nn.Module):
    def __init__(self,embeding_size,num_head,drop):
        super(Decoder,self).__init__()
        self.attention = ScaledDotProductAttention(d_model=embeding_size,d_k=embeding_size,d_v=embeding_size,h=num_head)
        self.mlp = Mlp(in_features=embeding_size,drop=drop)
        self.norm1 = nn.LayerNorm(embeding_size)
        self.norm2 = nn.LayerNorm(embeding_size)
    def forward(self,object,feature_path):
        feature_path_out = self.norm1(self.attention(feature_path,object,object) + feature_path)
        feature_path_out = self.norm2(self.mlp(feature_path_out) + feature_path_out)
        return feature_path_out

class Encoder_Decoder(nn.Module):
    def __init__(self,embeding_size,num_head,drop=0.1):
        super(Encoder_Decoder,self).__init__()
        self.encoder = Encoder(embeding_size=embeding_size,num_head=num_head,drop=drop)
        self.decoder = Decoder(embeding_size=embeding_size,num_head=num_head,drop=drop)
        
    def forward(self,input):
        object,feature_patch = input
        object_out = self.encoder(object,feature_patch,)
        feature_patch_out = self.decoder(object_out,feature_patch)

        return object_out,feature_patch_out
class FFmodel(nn.Module):
    def __init__(self,embeding_size,num_head,drop=0.1):
        super(FFmodel,self).__init__()
        self.attention = ScaledDotProductAttention(d_model=embeding_size,d_k=embeding_size,d_v=embeding_size,h=num_head)
        self.feedforward = PositionwiseFeedForward(d_in=embeding_size,d_hid=embeding_size*2,dropout=drop)
        self.layer_norm = nn.LayerNorm(embeding_size, eps=1e-6)
    
    def forward(self,x):
        residual = x
        x = self.attention(x,x,x)
        x = self.layer_norm(residual + x)

        return x
