import torch 
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class UnetBlock(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
    ):
        super(UnetBlock, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                               bias=True)
        # self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding,
                               bias=True)
        # self.norm2 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.PReLU()
        self.act2 = nn.PReLU()

    def forward(self, inp):
        out = self.conv1(inp)
        # out = self.norm1(out)
        out = self.act1(out)
        out = self.conv2(out)
        # out = self.norm2(out)
        out = self.act2(out)
        return out

class UnetResBlock(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
    ):
        super(UnetResBlock, self).__init__()
        padding = (kernel_size - 1) // 2

        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                               bias=True)
        # self.norm1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding,
                               bias=True)
        # self.norm2 = nn.BatchNorm3d(out_channels)
        self.act1 = nn.PReLU()
        self.act2 = nn.PReLU()


    def forward(self, inp):
        residual = inp
        out = self.conv1(inp)
        # out = self.norm1(out)
        out = self.act1(out)
        out = self.conv2(out)
        # out = self.norm2(out)

        out += residual
        out = self.act2(out)
        return out

class LKA3d_cross(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.conv0 = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.conv_spatial = nn.Conv3d(dim, dim, 3, stride=1, padding=3, groups=dim, dilation=3)

        # self.conv0 = nn.Conv3d(dim, dim, 5, padding=2, groups=dim)
        # self.conv_spatial = nn.Conv3d(dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3)
        self.conv1 = nn.Conv3d(dim, dim, 1)

    def forward(self, x,y):
        attn = self.conv0(y)
        attn = self.conv_spatial(attn)
        attn = attn.contiguous()
        attn = self.conv1(attn)
        return x * attn

class LKA_Attention3d_deform_cross(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.proj_1 = nn.Conv3d(d_model, d_model, 1)
        self.proj_2 = nn.Conv3d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = LKA3d_cross(d_model)
        self.proj_3 = nn.Conv3d(d_model, d_model, 1)
        self.res = UnetResBlock(d_model, d_model)

    def forward(self, x, y):
        x = self.proj_1(x)
        x = self.activation(x)
        y = self.proj_2(y)
        y = self.activation(y)

        y = self.spatial_gating_unit(x,y)
        x = self.proj_3(y)
        x = self.res(x)
        # x = x.reshape(B, C, H * W * D).permute(0, 2, 1)
        return x

class Attention_cross_inherit(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.proj_1 = nn.Conv3d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = LKA3d_cross(d_model)
        self.proj_2 = nn.Conv3d(d_model, d_model, 1)
        self.proj_3 = nn.Conv3d(d_model, d_model, 1)
        self.res = UnetBlock(d_model * 2, d_model)

    def forward(self, x, y, z):
        x = self.proj_1(x)
        x = self.activation(x)
        y = self.proj_2(y)
        y = self.activation(y)

        attn = self.spatial_gating_unit(x, y)
        x = self.proj_3(attn)
        x = torch.cat((x, z), 1)
        x = self.res(x)
        return x, attn


class Attention_cross_back(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.proj_1 = nn.Conv3d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = LKA3d_cross(d_model)
        self.proj_2 = nn.Conv3d(d_model, d_model, 1)
        self.proj_3 = nn.Conv3d(d_model, d_model, 1)
        self.up = self.decoder(d_model * 2, d_model)

    def forward(self, x, y):
        inp = y
        x = self.up(x)
        y = self.proj_1(x)
        x = self.activation(x)
        y = self.proj_2(y)
        y = self.activation(y)

        y = self.spatial_gating_unit(x, y)
        y = self.proj_3(y)
        return y + inp

    def decoder(self, in_channels, out_channels, kernel_size=2, stride=2, padding=0,
                output_padding=0, bias=True):
        layer = nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride,
                               padding=padding, output_padding=output_padding, bias=bias),
            nn.PReLU())
        return layer

class LKA3d(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.conv0 = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.conv_spatial = nn.Conv3d(dim, dim, 3, stride=1, padding=3, groups=dim, dilation=3)

        self.conv1 = nn.Conv3d(dim, dim, 1)

    def forward(self, x):
        u = x.clone()
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        attn = self.conv1(attn)

        return u * attn


class LKA_Attention3d(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.proj_1 = nn.Conv3d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = LKA3d(d_model)
        self.proj_2 = nn.Conv3d(d_model, d_model, 1)
        # self.res = UnetResBlock(d_model, d_model)

    def forward(self, x):
        # x = x.permute(0, 2, 1).reshape(B, C, H, W, D)  # B N C --> B C N --> B C H W D
        shortcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shortcut
        # x = self.res(x)
        # x = x.reshape(B, C, H * W * D).permute(0, 2, 1)
        return x


class LK_encoder(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=2, bias=False, batchnorm=False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.bias = bias
        self.batchnorm = batchnorm

        super(LK_encoder, self).__init__()

        self.layer_regularKernel = self.encoder_LK_encoder(self.in_channels, self.out_channels, kernel_size = 3, stride=1, padding=1, bias=self.bias, batchnorm = self.batchnorm)
        self.layer_largeKernel = self.encoder_LK_encoder(self.in_channels, self.out_channels, kernel_size = self.kernel_size, stride=self.stride, padding=self.padding, bias=self.bias, batchnorm = self.batchnorm)
        self.layer_oneKernel = self.encoder_LK_encoder(self.in_channels, self.out_channels, kernel_size = 1, stride=1, padding=0, bias=self.bias, batchnorm = self.batchnorm)
        self.layer_nonlinearity = nn.PReLU()
        # self.layer_batchnorm = nn.BatchNorm3d(num_features = self.out_channels)
    def encoder_LK_encoder(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False, batchnorm=False):
        if batchnorm:
            layer = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
                nn.BatchNorm3d(out_channels))
        else:
            layer = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias))
        return layer
    def forward(self, inputs):
        # print(self.layer_regularKernel)
        regularKernel = self.layer_regularKernel(inputs)
        largeKernel = self.layer_largeKernel(inputs)
        oneKernel = self.layer_oneKernel(inputs)
        # if self.layer_indentity:
        outputs = regularKernel + largeKernel + oneKernel + inputs
        # else:
        # outputs = regularKernel + largeKernel + oneKernel
        # if self.batchnorm:
            # outputs = self.layer_batchnorm(self.layer_batchnorm)
        return self.layer_nonlinearity(outputs)


class DC_encoder(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=2, bias=False, batchnorm=False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size1 = (kernel_size, 1, 1)
        self.kernel_size2 = (1, kernel_size, 1)
        self.kernel_size3 = (1, 1, kernel_size)
        self.padding = padding
        self.stride = stride
        self.bias = bias
        self.batchnorm = batchnorm

        super(DC_encoder, self).__init__()

        self.layer_regularKernel = self.encoder_LK_encoder(self.in_channels, self.out_channels, kernel_size=3, stride=1,
                                                           padding=1, bias=self.bias, batchnorm=self.batchnorm)
        self.dc_Kernel1 = self.encoder_LK_encoder(self.in_channels, self.out_channels,
                                                  kernel_size=self.kernel_size1, stride=self.stride,
                                                  padding=(1, 0, 0), bias=self.bias, batchnorm=self.batchnorm)
        self.dc_Kernel2 = self.encoder_LK_encoder(self.in_channels, self.out_channels,
                                                  kernel_size=self.kernel_size2, stride=self.stride,
                                                  padding=(0, 1, 0), bias=self.bias, batchnorm=self.batchnorm)
        self.dc_Kernel3 = self.encoder_LK_encoder(self.in_channels, self.out_channels,
                                                  kernel_size=self.kernel_size3, stride=self.stride,
                                                  padding=(0, 0, 1), bias=self.bias, batchnorm=self.batchnorm)
        self.layer_oneKernel = self.encoder_LK_encoder(self.in_channels, self.out_channels, kernel_size=1, stride=1,
                                                       padding=0, bias=self.bias, batchnorm=self.batchnorm)
        self.layer_nonlinearity = nn.PReLU()
        # self.layer_batchnorm = nn.BatchNorm3d(num_features = self.out_channels)

    def encoder_LK_encoder(self, in_channels, out_channels, kernel_size, stride, padding=(1,1,1), bias=False,
                           batchnorm=False):
        if batchnorm:
            layer = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
                nn.BatchNorm3d(out_channels))
        else:
            layer = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias))
        return layer

    def forward(self, inputs):
        # print(self.layer_regularKernel)
        regularKernel = self.layer_regularKernel(inputs)
        dc_Kernel1 = self.dc_Kernel1(inputs)
        dc_Kernel2 = self.dc_Kernel2(inputs)
        dc_Kernel3 = self.dc_Kernel3(inputs)
        oneKernel = self.layer_oneKernel(inputs)
        # if self.layer_indentity:
        outputs = regularKernel + dc_Kernel1 + dc_Kernel2 + dc_Kernel3 + oneKernel + inputs
        # else:
        # outputs = regularKernel + largeKernel + oneKernel
        # if self.batchnorm:
        # outputs = self.layer_batchnorm(self.layer_batchnorm)
        return self.layer_nonlinearity(outputs)


class UNet_Cross(nn.Module):
    def __init__(self, in_channel, n_classes, start_channel):
        self.in_channel = in_channel
        self.n_classes = n_classes
        self.start_channel = start_channel
        bias_opt = True

        super(UNet_Cross, self).__init__()
        self.eninput = self.encoder(self.in_channel, self.start_channel, bias=bias_opt)
        self.ec1 = LKA_Attention3d(d_model=self.start_channel)
        self.cross0 = LKA_Attention3d_deform_cross(self.start_channel)

        self.ec2 = self.encoder(self.start_channel, self.start_channel * 2, stride=2, bias=bias_opt)
        self.ec3 = LKA_Attention3d(d_model=self.start_channel * 2)
        self.correct1 = Attention_cross_back(self.start_channel)
        self.cross1 = Attention_cross_inherit(self.start_channel * 2)

        self.ec4 = self.encoder(self.start_channel * 2, self.start_channel * 4, stride=2, bias=bias_opt)
        self.ec5 = LKA_Attention3d(d_model=self.start_channel * 4)
        self.cross2 = Attention_cross_inherit(self.start_channel * 4)
        self.correct2 = Attention_cross_back(self.start_channel * 2)

        self.ec6 = self.encoder(self.start_channel * 4, self.start_channel * 8, stride=2, bias=bias_opt)
        self.ec7 = LKA_Attention3d(d_model=self.start_channel * 8)
        self.cross3 = Attention_cross_inherit(self.start_channel * 8)
        self.correct3 = Attention_cross_back(self.start_channel * 4)

        self.ec8 = self.encoder(self.start_channel * 8, self.start_channel * 8, stride=2, bias=bias_opt)
        self.ec9 = LKA_Attention3d(d_model=self.start_channel * 8)


        self.dc1 = self.encoder(self.start_channel * 8 * 2 + self.start_channel * 8 * 2 + self.start_channel * 8, self.start_channel * 8 * 2, kernel_size=3,
                                stride=1, bias=bias_opt)
        self.dc2 = self.encoder(self.start_channel * 8 * 2, self.start_channel * 4 * 2, kernel_size=3, stride=1, bias=bias_opt)
        self.dc3 = self.encoder(self.start_channel * 4 * 2 + self.start_channel * 4 * 2 + self.start_channel * 4, self.start_channel * 4 * 2, kernel_size=3,
                                stride=1, bias=bias_opt)
        self.dc4 = self.encoder(self.start_channel * 4 * 2, self.start_channel * 2 * 2, kernel_size=3, stride=1, bias=bias_opt)
        self.dc5 = self.encoder(self.start_channel * 2 * 2 + self.start_channel * 2 * 2 + self.start_channel * 2, self.start_channel * 4 * 2, kernel_size=3,
                                stride=1, bias=bias_opt)
        self.dc6 = self.encoder(self.start_channel * 4 * 2, self.start_channel * 2 * 2, kernel_size=3, stride=1, bias=bias_opt)
        self.dc7 = self.encoder(self.start_channel * 2 * 2 + self.start_channel * 1 * 2 + self.start_channel * 1, self.start_channel * 2 * 2, kernel_size=3,
                                stride=1, bias=bias_opt)
        self.dc8 = self.encoder(self.start_channel * 2 * 2, self.start_channel * 2 * 2, kernel_size=3, stride=1, bias=bias_opt)
        self.dc9 = self.outputs(self.start_channel * 2 * 2, self.n_classes, kernel_size=3, stride=1, padding=1, bias=False)
        # self.dc10 = self.outputs(self.start_channel * 2, self.n_classes, kernel_size=3, stride=1, padding=1, bias=False)

        self.up1 = self.decoder(self.start_channel * 16, self.start_channel * 16)
        self.up2 = self.decoder(self.start_channel * 8, self.start_channel * 8)
        self.up3 = self.decoder(self.start_channel * 4, self.start_channel * 4)
        self.up4 = self.decoder(self.start_channel * 4, self.start_channel * 4)

        self.down_cross0 = self.encoder(self.start_channel, self.start_channel * 2, stride=2, bias=bias_opt)
        self.down_cross1 = self.encoder(self.start_channel * 2, self.start_channel * 4, stride=2, bias=bias_opt)
        self.down_cross2 = self.encoder(self.start_channel * 4, self.start_channel * 8, stride=2, bias=bias_opt)

        # self.freeze_layers(self.ec1)
        # self.freeze_layers(self.ec2)
        # self.freeze_layers(self.ec3)
        # self.freeze_layers(self.ec4)
        # self.freeze_layers(self.ec5)
        # self.freeze_layers(self.ec6)
        # self.freeze_layers(self.ec7)
        # self.freeze_layers(self.ec8)
        # self.freeze_layers(self.ec9)

    def freeze_layers(self, start_layer):

        for param in start_layer.parameters():
            param.requires_grad = False

    def encoder(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                bias=False, batchnorm=False):
        if batchnorm:
            layer = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
                nn.BatchNorm3d(out_channels),
                nn.PReLU())
        else:
            layer = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
                nn.PReLU())
        return layer

    def decoder(self, in_channels, out_channels, kernel_size=2, stride=2, padding=0,
                output_padding=0, bias=True):
        layer = nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride,
                               padding=padding, output_padding=output_padding, bias=bias),
            nn.PReLU())
        return layer

    def outputs(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                bias=False, batchnorm=False):
        if batchnorm:
            layer = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
                nn.BatchNorm3d(out_channels),
                nn.Tanh())
        else:
            layer = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
                nn.Softsign())
        return layer

    def forward(self, x, y):
        m_e0 = self.eninput(x)
        m_e0 = self.ec1(m_e0)

        m_e1 = self.ec2(m_e0)
        m_e1 = self.ec3(m_e1)

        m_e2 = self.ec4(m_e1)
        m_e2 = self.ec5(m_e2)

        m_e3 = self.ec6(m_e2)
        m_e3 = self.ec7(m_e3)

        m_e4 = self.ec8(m_e3)
        m_e4 = self.ec9(m_e4)


        f_e0 = self.eninput(y)
        f_e0 = self.ec1(f_e0)

        f_e1 = self.ec2(f_e0)
        f_e1 = self.ec3(f_e1)

        f_e2 = self.ec4(f_e1)
        f_e2 = self.ec5(f_e2)

        f_e3 = self.ec6(f_e2)
        f_e3 = self.ec7(f_e3)

        f_e4 = self.ec8(f_e3)
        f_e4 = self.ec9(f_e4)

        c0 = self.cross0(m_e0, f_e0)
        c0_1 = self.down_cross0(c0)
        c1, attn1 = self.cross1(m_e1, f_e1, c0_1)
        c0 = self.correct1(attn1, c0)

        c1_2 = self.down_cross1(c1)
        c2, attn2 = self.cross2(m_e2, f_e2, c1_2)
        c1 = self.correct2(attn2, c1)

        c2_3 = self.down_cross2(c2)
        c3, attn3 = self.cross3(m_e3, f_e3, c2_3)
        c2 = self.correct3(attn3, c2)

        e4 = torch.cat((m_e4, f_e4),1) # 16
        e3 = torch.cat((m_e3, f_e3),1)
        e2 = torch.cat((m_e2, f_e2),1)
        e1 = torch.cat((m_e1, f_e1),1)  # 4
        e0 = torch.cat((m_e0, f_e0),1)

        d0 = torch.cat((self.up1(e4), e3), 1)
        d0 = torch.cat((d0, c3), 1)

        d0 = self.dc1(d0)
        d0 = self.dc2(d0)

        d1 = torch.cat((self.up2(d0), e2), 1)
        d1 = torch.cat((d1, c2), 1)

        d1 = self.dc3(d1)
        d1 = self.dc4(d1)

        d2 = torch.cat((self.up3(d1), e1), 1)
        d2 = torch.cat((d2, c1), 1)

        d2 = self.dc5(d2)
        d2 = self.dc6(d2)

        d3 = torch.cat((self.up4(d2), e0), 1)
        d3 = torch.cat((d3, c0), 1)
        d3 = self.dc7(d3)
        d3 = self.dc8(d3)

        f_xy = self.dc9(d3)
        #f_yx = self.dc10(d3)

        return f_xy#, f_yx

class SpatialTransform(nn.Module):
    def __init__(self):
        super(SpatialTransform, self).__init__()

    def forward(self, mov_image, flow, mod = 'bilinear'):
        d2, h2, w2 = mov_image.shape[-3:]
        grid_d, grid_h, grid_w = torch.meshgrid([torch.linspace(-1, 1, d2), torch.linspace(-1, 1, h2), torch.linspace(-1, 1, w2)])
        grid_h = grid_h.cuda().float()
        grid_d = grid_d.cuda().float()
        grid_w = grid_w.cuda().float()
        grid_d = nn.Parameter(grid_d, requires_grad=False)
        grid_w = nn.Parameter(grid_w, requires_grad=False)
        grid_h = nn.Parameter(grid_h, requires_grad=False)
        flow_d = flow[:,:,:,:,0]
        flow_h = flow[:,:,:,:,1]
        flow_w = flow[:,:,:,:,2]
        
        # Remove Channel Dimension
        disp_d = (grid_d + (flow_d)).squeeze(1)
        disp_h = (grid_h + (flow_h)).squeeze(1)
        disp_w = (grid_w + (flow_w)).squeeze(1)
        sample_grid = torch.stack((disp_w, disp_h, disp_d), 4)  # shape (N, D, H, W, 3)
        warped = torch.nn.functional.grid_sample(mov_image, sample_grid, mode = mod, align_corners = True)
        
        return warped

class DiffeomorphicTransform(nn.Module):
    def __init__(self, time_step=7):
        super(DiffeomorphicTransform, self).__init__()
        self.time_step = time_step

    def forward(self, flow):
    
        # print(flow.shape)
        d2, h2, w2 = flow.shape[-3:]
        grid_d, grid_h, grid_w = torch.meshgrid([torch.linspace(-1, 1, d2), torch.linspace(-1, 1, h2), torch.linspace(-1, 1, w2)])
        grid_h = grid_h.cuda().float()
        grid_d = grid_d.cuda().float()
        grid_w = grid_w.cuda().float()
        grid_d = nn.Parameter(grid_d, requires_grad=False)
        grid_w = nn.Parameter(grid_w, requires_grad=False)
        grid_h = nn.Parameter(grid_h, requires_grad=False)
        flow = flow / (2 ** self.time_step)
        
        
        for i in range(self.time_step):
            flow_d = flow[:,0,:,:,:]
            flow_h = flow[:,1,:,:,:]
            flow_w = flow[:,2,:,:,:]
            disp_d = (grid_d + flow_d).squeeze(1)
            disp_h = (grid_h + flow_h).squeeze(1)
            disp_w = (grid_w + flow_w).squeeze(1)
            
            deformation = torch.stack((disp_w, disp_h, disp_d), 4)  # shape (N, D, H, W, 3)
            flow = flow + torch.nn.functional.grid_sample(flow, deformation, mode='bilinear', padding_mode="border", align_corners = True)
        return flow


def smoothloss(y_pred):
    d2, h2, w2 = y_pred.shape[-3:]
    dy = torch.abs(y_pred[:,:,1:, :, :] - y_pred[:,:, :-1, :, :]) / 2 * d2
    dx = torch.abs(y_pred[:,:,:, 1:, :] - y_pred[:,:, :, :-1, :]) / 2 * h2
    dz = torch.abs(y_pred[:,:,:, :, 1:] - y_pred[:,:, :, :, :-1]) / 2 * w2
    return (torch.mean(dx * dx)+torch.mean(dy*dy)+torch.mean(dz*dz))/3.0

"""
Normalized local cross-correlation function in Pytorch. Modified from https://github.com/voxelmorph/voxelmorph.
"""
class NCC(torch.nn.Module):
    """
    local (over window) normalized cross correlation
    """
    def __init__(self, win=9, eps=1e-5):
        super(NCC, self).__init__()
        self.win_raw = win
        self.eps = eps
        self.win = win

    def forward(self, I, J):
        ndims = 3
        win_size = self.win_raw
        self.win = [self.win_raw] * ndims

        weight_win_size = self.win_raw
        weight = torch.ones((1, 1, weight_win_size, weight_win_size, weight_win_size), device=I.device, requires_grad=False)
        conv_fn = F.conv3d

        # compute CC squares
        I2 = I*I
        J2 = J*J
        IJ = I*J

        # compute filters
        # compute local sums via convolution
        I_sum = conv_fn(I, weight, padding=int(win_size/2))
        J_sum = conv_fn(J, weight, padding=int(win_size/2))
        I2_sum = conv_fn(I2, weight, padding=int(win_size/2))
        J2_sum = conv_fn(J2, weight, padding=int(win_size/2))
        IJ_sum = conv_fn(IJ, weight, padding=int(win_size/2))

        # compute cross correlation
        win_size = np.prod(self.win)
        u_I = I_sum/win_size
        u_J = J_sum/win_size

        cross = IJ_sum - u_J*I_sum - u_I*J_sum + u_I*u_J*win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I*u_I*win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J*u_J*win_size

        cc = cross * cross / (I_var * J_var + self.eps)

        # return negative cc.
        return -1.0 * torch.mean(cc)

class NCC_vxm(torch.nn.Module):
    """
    Local (over window) normalized cross correlation loss.
    """

    def __init__(self, win=None):
        super(NCC_vxm, self).__init__()
        self.win = win

    def forward(self, y_true, y_pred):

        Ii = y_true
        Ji = y_pred

        # get dimension of volume
        # assumes Ii, Ji are sized [batch_size, *vol_shape, nb_feats]
        ndims = len(list(Ii.size())) - 2
        assert ndims in [1, 2, 3], "volumes should be 1 to 3 dimensions. found: %d" % ndims

        # set window size
        win = [9] * ndims if self.win is None else self.win

        # compute filters
        sum_filt = torch.ones([1, 1, *win]).to("cuda")

        pad_no = math.floor(win[0] / 2)

        if ndims == 1:
            stride = (1)
            padding = (pad_no)
        elif ndims == 2:
            stride = (1, 1)
            padding = (pad_no, pad_no)
        else:
            stride = (1, 1, 1)
            padding = (pad_no, pad_no, pad_no)

        # get convolution function
        conv_fn = getattr(F, 'conv%dd' % ndims)

        # compute CC squares
        I2 = Ii * Ii
        J2 = Ji * Ji
        IJ = Ii * Ji

        I_sum = conv_fn(Ii, sum_filt, stride=stride, padding=padding)
        J_sum = conv_fn(Ji, sum_filt, stride=stride, padding=padding)
        I2_sum = conv_fn(I2, sum_filt, stride=stride, padding=padding)
        J2_sum = conv_fn(J2, sum_filt, stride=stride, padding=padding)
        IJ_sum = conv_fn(IJ, sum_filt, stride=stride, padding=padding)

        win_size = np.prod(win)
        u_I = I_sum / win_size
        u_J = J_sum / win_size

        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size

        cc = cross * cross / (I_var * J_var + 1e-5)

        return -torch.mean(cc)

class Dice:
    """
    N-D dice for segmentation
    """

    def loss(self, y_true, y_pred):
        ndims = len(list(y_pred.size())) - 2
        vol_axes = list(range(2, ndims + 2))
        top = 2 * (y_true * y_pred).sum(dim=vol_axes)
        bottom = torch.clamp((y_true + y_pred).sum(dim=vol_axes), min=1e-5)
        dice = torch.mean(top / bottom)
        return -dice

class MSE:
    """
    Mean squared error loss.
    """

    def loss(self, y_true, y_pred):
        return torch.mean((y_true - y_pred) ** 2)

class SAD:
    """
    Mean squared error loss.
    """

    def loss(self, y_true, y_pred):
        return torch.mean(torch.abs(y_true - y_pred))
