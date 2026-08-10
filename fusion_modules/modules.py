import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath
from mmdet.registry import MODELS
from mmengine.model import ModuleList
from torch import Tensor
import warnings
try:
    from fairscale.nn.checkpoint import checkpoint_wrapper
except Exception:
    checkpoint_wrapper = None
import math
from typing import List, Optional, Tuple


__all__ = [
    'SimpleFusion', 'ConcatFusion', 
    'DifferentialAttentionFusion','Bridge',
]

def generate_cosine_positional_encoding(d_model, height, width, device='cpu'):
    pe = torch.zeros(d_model, height, width, device=device)
    div_term = torch.exp(torch.arange(0., d_model, 2) * -(math.log(10000.0) / d_model))
    pos_y, pos_x = torch.meshgrid(torch.arange(0., height), torch.arange(0., width))
    pe[0::2, :, :] = torch.sin(pos_y * div_term[:, None, None])
    pe[1::2, :, :] = torch.cos(pos_x * div_term[:, None, None])
    return pe


class FusionModule(nn.Module):
    def __init__(self, **kwargs):
        super(FusionModule, self).__init__()

    def forward(self, x_rgb, x_ir, *args, **kwargs):
        if isinstance(x_rgb, (list, tuple)) and isinstance(x_ir, (list, tuple)):
            return self.forward_list(x_rgb, x_ir, *args, **kwargs)
        return self.forward_tensor(x_rgb, x_ir, *args, **kwargs)
    
    def forward_tensor(self, x_rgb, x_ir, *args, **kwargs):
        # x_rgb and x_ir are tensor of concatented features from different levels
        spatial_shapes = kwargs.get('spatial_shapes', None)
        assert spatial_shapes is not None, "spatial_shapes must be provided"
        outs = []
        x1_splits = torch.split(x_rgb, [h*w for h,w in spatial_shapes], dim=1)
        x2_splits = torch.split(x_ir, [h*w for h,w in spatial_shapes], dim=1)
        for i in range(len(spatial_shapes)):
            x_rgb_lvl = x1_splits[i].view(x_rgb.size(0), spatial_shapes[i][0], spatial_shapes[i][1], x_rgb.size(2)).permute(0, 3, 1, 2)
            x_ir_lvl = x2_splits[i].view(x_ir.size(0), spatial_shapes[i][0], spatial_shapes[i][1], x_ir.size(2)).permute(0, 3, 1, 2)
            out = self.fusion_block[i](x_rgb_lvl, x_ir_lvl, *args, **kwargs)
            out = out.permute(0, 2, 3, 1).view(x_rgb.size(0), -1, out.size(1))
            outs.append(out)
        outs = torch.cat(outs, dim=1)
        return outs

    def forward_list(self, x_rgb, x_ir, *args, **kwargs):
        # x_rgb and x_ir are tensor of concatented features from different levels
        outs = []
        for i in range(len(x_rgb)):
            x_rgb_lvl = x_rgb[i]
            x_ir_lvl = x_ir[i]
            out = self.fusion_block[i](x_rgb_lvl, x_ir_lvl, *args, **kwargs)
            outs.append(out)
        return outs



@MODELS.register_module()
class SimpleFusion(FusionModule):
    def __init__(self, **kwargs):
        super(SimpleFusion, self).__init__()
        
    def forward(self, x_rgb, x_ir, *args, **kwargs):
       if isinstance(x_rgb, (list, tuple)) and isinstance(x_ir, (list, tuple)):
            return [(x_rgb[i] + x_ir[i]) / 2.0 for i in range(len(x_rgb))]
       return (x_rgb + x_ir) / 2.0

class ConvFusionBlock(nn.Module):
    def __init__(self, in_channels=256, init_sum=False, **kwargs):
        super(ConvFusionBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels*2, in_channels, kernel_size=1, bias=False)
        if not init_sum:
            nn.init.trunc_normal_(self.conv.weight, std=0.01, a=-0.02, b=0.02)
        else:
            Cin = self.conv.in_channels
            Cout = self.conv.out_channels
            assert Cin == 2 * Cout, "Expected concatenation of two equal parts"
            with torch.no_grad():
                self.conv.weight.zero_()
                for c in range(Cout):
                    self.conv.weight[c, c, 0, 0] = 1.0           # x1
                    self.conv.weight[c, Cout + c, 0, 0] = 1.0    # x2

    def forward(self, x_rgb, x_ir, *args, **kwargs):
        x = torch.cat([x_rgb, x_ir], dim=1)
        out = self.conv(x)
        return out


@MODELS.register_module()
class ConcatFusion(FusionModule):
    def __init__(self, in_channels=[256, 256, 256, 256], init_sum=False, **kwargs):
        super(ConcatFusion, self).__init__()
        self.fusion_block = nn.ModuleList()
        self.init_sum = init_sum
        for c in in_channels:
            self.fusion_block.append(ConvFusionBlock(in_channels=c, init_sum=init_sum))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine=True, memory_efficient=False):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter('weight', None)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        if self.weight is not None:
            output = output * self.weight
        return output

    def extra_repr(self) -> str:
        return f'dim={self.dim}, eps={self.eps}, elementwise_affine={self.elementwise_affine}'
    
class LayerNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super(LayerNorm2d, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        # x: B, C, H, W
        mean = x.mean(dim=[2,3], keepdim=True)
        var = x.var(dim=[2,3], keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        x = x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
        return x
    
class SwiGLUFFN(nn.Module):
    def __init__(self, input_dim=256, init_zeros=True):
        super(SwiGLUFFN, self).__init__()
        hidden_dim = input_dim * 8 // 3
        self.fc1 = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden_dim, input_dim, kernel_size=1)
        self.fcg = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)
        self.norm = LayerNorm2d(input_dim)
        nn.init.trunc_normal_(self.fc2.weight, std=0.02)
        nn.init.constant_(self.fc2.bias, 0)

    def forward(self, x):
        x_norm = self.norm(x)
        o1 = F.silu(self.fc1(x_norm)) * self.fcg(x_norm)
        o = self.fc2(o1) + x
        return o

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=1, repeats=n_rep)"""
    bs, n_kv_heads, slen, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, None, :, :]
        .expand(bs, n_kv_heads, n_rep, slen, head_dim)
        .reshape(bs, n_kv_heads * n_rep, slen, head_dim)
    )

class DifferentialAttn(nn.Module):
    def __init__(self, input_dim=256, num_heads=8, init_lambda=0.2, linear_approx=True, **kwargs):
        super(DifferentialAttn, self).__init__()
        self.input_dim = input_dim
        self.linear_approx = linear_approx
        self.rgb  = nn.Conv2d(input_dim, input_dim*3, kernel_size=1, bias=False)
        self.ir   = nn.Conv2d(input_dim, input_dim*3, kernel_size=1, bias=False)

        self.pre_norm = RMSNorm(input_dim, elementwise_affine=False)
        self.pre_norm2 = RMSNorm(input_dim, elementwise_affine=False)


        self.out_proj = nn.Conv2d(input_dim, input_dim, kernel_size=1, bias=False)
        self.out_proj2 = nn.Conv2d(input_dim, input_dim, kernel_size=1, bias=False)
       

        self.ffn = SwiGLUFFN(input_dim)
        self.ffn2 = SwiGLUFFN(input_dim)

        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads // 2
        self.lambd_init = nn.Parameter(torch.ones(1)*init_lambda, requires_grad=False)
        self.lamb_q1 = nn.Parameter(torch.zeros(self.head_dim*2, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lamb_k1 = nn.Parameter(torch.zeros(self.head_dim*2, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lamb_q2 = nn.Parameter(torch.zeros(self.head_dim*2, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lamb_k2 = nn.Parameter(torch.zeros(self.head_dim*2, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.norm1 = RMSNorm(self.head_dim*2)
        self.norm2 = RMSNorm(self.head_dim*2)
        self.reset_parameters()
    
    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.01, a=-0.02, b=0.02)

    def get_lambd(self, q):
        a1,b1 = self.lamb_q1.split([self.head_dim, self.head_dim], dim=0)
        c1,d1 = self.lamb_k1.split([self.head_dim, self.head_dim], dim=0)
        a2,b2 = self.lamb_q2.split([self.head_dim, self.head_dim], dim=0)
        c2,d2 = self.lamb_k2.split([self.head_dim, self.head_dim], dim=0)
        lambda_11 = torch.exp(torch.sum(a1 * c1, dim=-1).float()).type_as(q)
        lambda_21 = torch.exp(torch.sum(a2 * c2, dim=-1).float()).type_as(q)
        lambda_12 = torch.exp(torch.sum(b1 * d1, dim=-1).float()).type_as(q)
        lambda_22 = torch.exp(torch.sum(b2 * d2, dim=-1).float()).type_as(q)

        lambd1 = lambda_11 - lambda_21 + self.lambd_init
        lambd2 = lambda_12 - lambda_22 + self.lambd_init
        return lambd1, lambd2
    
    def attention(self, q, k , v , lambd ,mask = None):
        bs , n_heads, token, head_dim = q.shape
        q = q.view(bs, 2, n_heads//2, token, head_dim)
        k = k.view(bs, 2, n_heads//2, token, head_dim)
        v = v.unsqueeze(1).repeat(1,2,1,1,1)
        attn = q @ k.transpose(-2, -1) / math.sqrt(head_dim)  # B, 2, num_heads//2, token, token
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2).unsqueeze(-1)  # bs, 1, 1, token, 1
            attn = attn.masked_fill(mask.bool(), float('-inf'))
        attn = F.softmax(attn, dim=-1) # B, 2, num_heads//2, token, token
        out = attn @ v  # B, 2, num_heads//2, token, head_dim
        return out[:,0] - lambd * out[:,1]

    def forward(self, rgb, ir, mask=None, *args, **kwargs):
        if not self.training and hasattr(self, 'pos_embed'):
            pos_embed = self.pos_embed
        else:
            _, c, h, w = rgb.size()
            device = rgb.device
            pos_embed = generate_cosine_positional_encoding(c, h, w, device=device)

        bs, c, h, w = rgb.size()
        device = rgb.device
        rgb_ = self.pre_norm(rgb)
        ir_ = self.pre_norm2(ir)

        qkv_rgb = self.rgb(rgb_)  # b, c*2, h, w
        qkv_ir = self.ir(ir_)  # b, c*2, h,

        q_rgb, k_rgb, v_rgb = qkv_rgb.chunk(3, dim=1)
        q_ir, k_ir, v_ir = qkv_ir.chunk(3, dim=1)
        q_rgb = q_rgb + pos_embed
        k_ir = k_ir + pos_embed


        q_ir = q_ir + pos_embed
        k_rgb = k_rgb + pos_embed

        q_rgb = q_rgb.view(bs, self.num_heads*2, self.head_dim, h, w).flatten(3).permute(0, 1, 3, 2)  # b, num_heads*2, hw, head_dim
        k_ir = k_ir.view(bs,self.num_heads*2, self.head_dim, h, w).flatten(3).permute(0, 1, 3, 2)  # b, num_heads*2, hw, head_dim
        v_ir = v_ir.view(bs, -1, self.head_dim*2, h, w).flatten(3).permute(0, 1, 3, 2)  # b, num_heads, hw, head_dim*2
        

        q_ir = q_ir.view(bs, self.num_heads*2, self.head_dim, h, w).flatten(3).permute(0, 1, 3, 2)  # b, num_heads*2, hw, head_dim
        k_rgb = k_rgb.view(bs, self.num_heads*2, self.head_dim, h, w).flatten(3).permute(0, 1, 3, 2)  # b, num_heads*2, hw, head_dim
        v_rgb = v_rgb.view(bs, -1, self.head_dim*2, h, w).flatten(3).permute(0, 1, 3, 2)  # b, num_heads, hw, head_dim*2
        
    
        lambda1, lambda2 = self.get_lambd(q_rgb)
        if not self.linear_approx:
            out_rgb = self.attention(q_rgb, k_ir, v_ir, lambda1, mask)
            out_ir = self.attention(q_ir, k_rgb, v_rgb, lambda2, mask)
        else:
            out_rgb = self.linearisation(q_rgb, k_ir, v_ir, lambda1, mask)
            out_ir = self.linearisation(q_ir, k_rgb, v_rgb, lambda2, mask)

        out_rgb = self.norm1(out_rgb)*(1-self.lambd_init) # bs num_heads hw head_dim
        out_ir = self.norm2(out_ir)*(1-self.lambd_init)

        out_rgb = out_rgb.permute(0, 1, 3, 2).reshape(bs, -1, h, w)
        out_ir = out_ir.permute(0, 1, 3, 2).reshape(bs, -1, h, w)

        out_rgb = self.out_proj(out_rgb)
        out_ir = self.out_proj2(out_ir)


        out_rgb = self.ffn(out_rgb + rgb)
        out_ir = self.ffn2(out_ir + ir)


        return out_rgb, out_ir
        
    
    # force fp16 to fp32 to avoid nan in linear attention
    @torch.cuda.amp.autocast(enabled=False)
    def linearisation(self, q, k, v, lambd, mask=None):
        # q bs n*2 , token, head_dim
        # v bs n , token, head_dim*2
        bs , n_heads, token, head_dim = q.shape
        original_dtype = q.dtype
        q = q.float()
        k = k.float()
        v = v.float()
        q = F.elu(q) + 1
        k = F.elu(k) + 1
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(-1)  # bs, 1, token, 1
            k = k.masked_fill(mask.bool(), 0)
            v = v.masked_fill(mask.bool(), 0)
        
        q = q.view(bs, 2, n_heads//2, token, head_dim)
        k = k.view(bs, 2, n_heads//2, token, head_dim)
        v = v.unsqueeze(1).repeat(1,2,1,1,1)
        context = torch.einsum('bghnd, bghne->bghde', k, v)  # B, 2, num_heads//2, head_dim, head_dim*2
        ksum = k.sum(dim=3)  # bs, 2, num_heads//2, head_dim
        norm = torch.einsum('bghnd, bghd->bghn', q, ksum).unsqueeze(-1) + 1e-6  # bs, 2, num_heads//2, token, 1
        out = torch.einsum('bghnd, bghde->bghne', q, context) / norm  # bs, 2, num_heads//2, token, head_dim*2
        out = out[:,0] - lambd * out[:,1]
        return out.to(original_dtype)


@MODELS.register_module()
class DifferentialAttentionBlock(nn.Module):
    def __init__(self, input_dim=256, num_heads=8, num_blocks=2, shared=True, init_lambda=0.2, **kwargs):
        super(DifferentialAttentionBlock, self).__init__()
        if shared:
            self.diff_attn = DifferentialAttn(input_dim=input_dim, num_heads=num_heads, init_lambda=init_lambda)
        else:
            self.diff_attn = nn.ModuleList()
            for m in range(num_blocks):
                init_lambda = 0.8 - 0.6*math.exp(-0.3*m)
                diff_attn_block = DifferentialAttn(input_dim=input_dim, num_heads=num_heads, init_lambda=init_lambda)
                self.diff_attn.append(diff_attn_block)
        self.num_blocks = num_blocks
        self.shared = shared

    def forward(self, x_rgb, x_ir, *args, **kwargs):
        if self.shared:
            for _ in range(self.num_blocks):
                x_rgb, x_ir = self.diff_attn(x_rgb, x_ir)
        else:
            for i in range(self.num_blocks):
                diff_attn = self.diff_attn[i]
                x_rgb, x_ir = diff_attn(x_rgb, x_ir)

        out_rgb = x_rgb
        out_ir =  x_ir
        return out_rgb+out_ir
    
@MODELS.register_module()    
class DifferentialAttentionFusion(FusionModule):
    def __init__(self, in_channels=[256, 256, 256, 256], 
                 num_heads=[4, 4, 4, 4], num_blocks=[1, 1, 1, 1], 
                 shared=False, 
                 **kwargs):
        super(DifferentialAttentionFusion, self).__init__()
        self.num_levels = len(in_channels)
        assert len(num_blocks) == self.num_levels, "num_blocks length must match num_levels"
        assert len(num_heads) == self.num_levels, "num_heads length must match num_levels"
        self.fusion_block = nn.ModuleList()
        for i in range(self.num_levels):
            diff_attn_block = DifferentialAttentionBlock(input_dim=in_channels[i], 
                                                         num_heads=num_heads[i], 
                                                         num_blocks=num_blocks[i], 
                                                         shared=shared)
            self.fusion_block.append(diff_attn_block)





class TextFuse(nn.Module):
    def __init__(self, input_dim=256, text_dim=512, reduction=16, d_k=128, alpha_init=-0.3, beta_init=0.1):
        super(TextFuse, self).__init__()

        mid_channels = max(input_dim // reduction, 8)
        self.attention_gen = nn.Sequential(
            nn.Conv2d(input_dim, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, input_dim, kernel_size=1, bias=False),
            nn.Sigmoid()  # Spatial attention weights [0, 1]
        )
        
        # Cross-modality interaction (lightweight)
        self.cross_conv = nn.Sequential(
            nn.Conv2d(input_dim * 2, input_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(input_dim),
            nn.SiLU(inplace=True)
        )
        
        # Residual weight for stability (learnable)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.text_query_proj = nn.Linear(text_dim, d_k)
        self.rgb_key_proj = nn.Conv2d(input_dim, d_k, kernel_size=1)
        self.ir_key_proj = nn.Conv2d(input_dim, d_k, kernel_size=1)

        self.alpha = nn.Parameter(torch.ones(1) * alpha_init)
        self.beta = nn.Parameter(torch.ones(1) * beta_init)
        self.error_estimator = nn.Sequential(
            nn.Conv2d(input_dim, input_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(input_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(input_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_dim, input_dim, kernel_size=1),
        )
        
        # Consensus Estimator（处理 M_cons 分支，结构相同但参数独立）
        self.cons_estimator = nn.Sequential(
            nn.Conv2d(input_dim, input_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(input_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(input_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_dim, input_dim, kernel_size=1),
        )


    def forward(self, rgb_feats, ir_feats, *args, **kwargs):
        text_feats = kwargs.get('text_feats', args[0] if args else None)
        ir_feats_aligned = self.forward_ir(rgb_feats, ir_feats, text_feats)
        attention_map = self.attention_gen(ir_feats_aligned)
        
        # Apply attention to RGB features
        x_rgb_attended = rgb_feats * attention_map
        
        # Cross-modality fusion
        combined = torch.cat([x_rgb_attended, ir_feats_aligned], dim=1)
        fused = self.cross_conv(combined)
        
        # Residual connection with learnable weight
        output = rgb_feats + self.gamma * fused

        return output

    def forward_ir(self, rgb_feats, ir_feats, text_feats):
        B, C_rgb, H, W = rgb_feats.shape
        _, C_ir, _, _ = ir_feats.shape
        
        # 尺寸对齐
        if ir_feats.shape[-2:] != rgb_feats.shape[-2:]:
            ir_feats = F.interpolate(ir_feats, size=(H, W), mode='bilinear', align_corners=False)
        
        Q = self.text_query_proj(text_feats)  # (B, N, 2, d_k)
        Q_rgb = Q[:, :, 0, :]  # (B, N, d_k)
        Q_ir = Q[:, :, 1, :]   # (B, N, d_k)
        K_rgb = self.rgb_key_proj(rgb_feats)  # (B, d_k, H, W)
        K_rgb_flat = K_rgb.view(B, K_rgb.size(1), H * W)  # (B, d_k, H*W)
        K_ir = self.ir_key_proj(ir_feats)  # (B, d_k, H, W)
        K_ir_flat = K_ir.view(B, K_ir.size(1), H * W)  # (B, d_k, H*W)
        
        d_k_sqrt = Q_rgb.size(-1) ** 0.5
        attn_logits_rgb = torch.bmm(Q_rgb, K_rgb_flat)  # (B, N, H*W)
        A_rgb = torch.sigmoid(attn_logits_rgb / d_k_sqrt)  # (B, N, H*W), 值在 [0, 1]
        attn_logits_ir = torch.bmm(Q_ir, K_ir_flat)  # (B, N, H*W)
        A_ir = torch.sigmoid(attn_logits_ir / d_k_sqrt)  # (B, N, H*W), 值在 [0, 1]
        

        M_err_per_class = A_ir * (1 - A_rgb)  # (B, N, H*W)
        M_err = M_err_per_class.mean(dim=1)  # (B, H*W)
        
        M_cons_per_class = A_ir * A_rgb  # (B, N, H*W)
        M_cons = M_cons_per_class.mean(dim=1)  # (B, H*W)
        

        M_err_min = M_err.min(dim=-1, keepdim=True)[0]
        M_err_max = M_err.max(dim=-1, keepdim=True)[0]
        M_err_range = torch.clamp(M_err_max - M_err_min, min=1e-6)
        M_err = (M_err - M_err_min) / M_err_range
        M_err_spatial = M_err.view(B, 1, H, W)
        
        M_cons_min = M_cons.min(dim=-1, keepdim=True)[0]
        M_cons_max = M_cons.max(dim=-1, keepdim=True)[0]
        M_cons_range = torch.clamp(M_cons_max - M_cons_min, min=1e-6)
        M_cons = (M_cons - M_cons_min) / M_cons_range
        M_cons_spatial = M_cons.view(B, 1, H, W)
        

        F_extracted_err = ir_feats * M_err_spatial
        Error_map = self.error_estimator(F_extracted_err)
        
        F_extracted_cons = ir_feats * M_cons_spatial
        Cons_map = self.cons_estimator(F_extracted_cons)
        

        ir_corrected = ir_feats * (1 + self.beta * Cons_map) * (1 - self.alpha * Error_map)
        return ir_corrected
    


@MODELS.register_module()
class Bridge(FusionModule):
    def __init__(self, in_channels=[256, 256, 256, 256], text_dim=256, 
                 reduction=4, d_k=128, alpha_init=-0.5, beta_init=0.5, **kwargs):
        super(Bridge, self).__init__()
        self.fusion_block = nn.ModuleList()
        for input_dim in in_channels:
            block = TextFuse(input_dim=input_dim, text_dim=text_dim, reduction=reduction, d_k=d_k, alpha_init=alpha_init, beta_init=beta_init)
            self.fusion_block.append(block)
