import torch
import numpy as np
import scipy
from scipy import stats
import math
from tqdm import tqdm
from utils.engine import DDPMSampler
from model.UNet import UNet
from datasets_our import get_dataset, data_transform, inverse_data_transform
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
from torch.autograd import Variable
from torchdiffeq import odeint
import math
from PIL import Image
import torchvision.transforms.functional as TF
import torchvision.transforms as transforms
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision
import itertools
import shutil
import time
import os
from pathlib import Path
from torch.utils.data import DataLoader
current_file_path = Path(__file__).resolve()
from datasets import load_dataset#, Image
from models.DDPM.unet import create_model
from models.DDPM.config import load_yaml
T = 1000

class SimpleCNN256(nn.Module):
    
    def __init__(self):
        super(SimpleCNN256, self).__init__()
        
        self.act = nn.ReLU()
        self.pool2 = nn.AvgPool2d(2, 2)
        self.pool4 = nn.AvgPool2d(2, 4)
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1) # Size 64
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1) # Size 16
        self.conv3 = nn.Conv2d(64, 128, 3, 1, 1) # Size 4
        self.conv4 = nn.Conv2d(128, 256, 3, 1, 1) # Size 2
        self.fc = nn.Linear(1024, T)
    
    def forward(self, x):
        x = self.pool4(self.act(self.conv1(x)))
        x = self.pool4(self.act(self.conv2(x)))
        x = self.pool4(self.act(self.conv3(x)))
        x = self.pool2(self.act(self.conv4(x)))
        x = x.flatten(start_dim=1)
        x = self.fc(x)
        return x

sigma_max = 1000
def sample_joint(x, sigma_max, sigma_min=0.01):
    sigmas = torch.tensor(
            np.exp(np.linspace(np.log(sigma_max), np.log(sigma_min),
                               T))).float().to(x.device)
    y = torch.randint(0, T, size=[x.shape[0]]).to(x.device)
    x = x + sigmas[y].reshape(-1,1,1,1) * torch.randn_like(x).to(x.device)
    return x, y

def get_sigmas(config):
    if config.model.sigma_dist == 'geometric':
        sigmas = torch.tensor(
            np.exp(np.linspace(np.log(config.model.sigma_begin), np.log(config.model.sigma_end),
                               config.model.num_classes))).float().to(config.device)
    elif config.model.sigma_dist == 'uniform':
        sigmas = torch.tensor(
            np.linspace(config.model.sigma_begin, config.model.sigma_end, config.model.num_classes)
        ).float().to(config.device)
    else:
        raise NotImplementedError('sigma distribution not supported')
    return sigmas

def get_gammas(config):
    if config.model.gamma_dist == 'geometric':
        gammas = torch.tensor(
            np.exp(np.linspace(np.log(config.model.gamma_begin), np.log(config.model.gamma_end),
                               config.model.num_classes))).float().to(config.device)
    elif config.model.gamma_dist == 'uniform':
        gammas = torch.tensor(
            np.linspace(config.model.gamma_begin, config.model.gamma_end, config.model.num_classes)
        ).float().to(config.device)

    else:
        raise NotImplementedError('gamma distribution not supported')

    return gammas

def get_B_batch(y_observe, H):
    diag_y = torch.diag_embed(y_observe)
    result = torch.matmul(diag_y, H)
    return result
def mat_by_vec_batch(H, v):
    v1 = v.view(v.shape[0],-1,1)
    result = torch.matmul(H,v1)
    result = result.view(v.shape[0],H.shape[0])
    return result
def mat_by_vecB_batch(B,v):
    v1 = v.view(v.shape[0],-1,1)
    result = torch.matmul(B,v1)
    result = result.view(v.shape[0],B.shape[1])
    return result
def get_singular_value_batch(B):
    result = torch.linalg.svdvals(B)
    max_values, _ = torch.max(result, dim=1) 
    return max_values
def gaussian_cdf(X):
    normal_dist = torch.distributions.Normal(loc=0, scale=1)
    cdf_values = normal_dist.cdf(X)
    return cdf_values
def trans_phi(X):
    return torch.exp(-(X**2)/2)/torch.clamp(gaussian_cdf(X),min = 1e-4, max = 1 - 1e-4)

def trans_phi_mb(X1,X2):
    return (torch.exp(-(X1**2)/2) - torch.exp(-(X2**2)/2) )/torch.clamp(gaussian_cdf(X1) - gaussian_cdf(X2), min = 1e-4, max = 1 - 1e-4)
'''
Proposed by Yang Song, normal anneal Langevine dynamics
'''
@torch.no_grad()
def anneal_Langevin_dynamics(x_mod, scorenet, sigmas, n_steps_each=200, step_lr=0.000008,
                             final_only=False, verbose=False, denoise=True):
    images = []

    with torch.no_grad():
        for c, sigma in enumerate(sigmas):
            labels = torch.ones(x_mod.shape[0], device=x_mod.device) * c
            labels = labels.long()
            step_size = step_lr * (sigma / sigmas[-1]) ** 2
            for s in range(n_steps_each):
                grad = scorenet(x_mod, labels)

                noise = torch.randn_like(x_mod)
                grad_norm = torch.norm(grad.view(grad.shape[0], -1), dim=-1).mean()
                noise_norm = torch.norm(noise.view(noise.shape[0], -1), dim=-1).mean()
                x_mod = x_mod + step_size * grad + noise * np.sqrt(step_size * 2)

                image_norm = torch.norm(x_mod.view(x_mod.shape[0], -1), dim=-1).mean()
                snr = np.sqrt(step_size / 2.) * grad_norm / noise_norm
                grad_mean_norm = torch.norm(grad.mean(dim=0).view(-1)) ** 2 * sigma ** 2

                if not final_only:
                    images.append(x_mod.to('cpu'))
                if verbose:
                    print("level: {}, step_size: {}, grad_norm: {}, image_norm: {}, snr: {}, grad_mean_norm: {}".format(
                        c, step_size, grad_norm.item(), image_norm.item(), snr.item(), grad_mean_norm.item()))


                    print("recovered value: class: {}, step_size: {}, mean {}, max {}".format(c, step_size, x_mod.abs().mean(),
                                                                         x_mod.abs().max()))
        if denoise:
            last_noise = (len(sigmas) - 1) * torch.ones(x_mod.shape[0], device=x_mod.device)
            last_noise = last_noise.long()
            x_mod = x_mod + sigmas[-1] ** 2 * scorenet(x_mod, last_noise)
            images.append(x_mod.to('cpu'))

        if final_only:
            return [x_mod.to('cpu')]
        else:
            return images

'''
QCS-SGM++
'''

@torch.no_grad()
def anneal_Langevin_dynamics_linear_inverse(x_mod,y_observe, y_lower, y_upper, num_bits, delta, scorenet, sigmas, H, noise_var, image_size,
                                        n_steps_each=100, step_lr=0.000008, likelihood_scale = 1, quantization = False, NumIter_EP = 3, final_only=False):
    """
    pasteriror sampling for linear inverse, particularly including quantized CS.
    """
    images = []

    A_mat = torch.matmul(H,H.t())
    D_common, U_common = torch.linalg.eigh(A_mat)

    x_mod = x_mod.view(-1, x_mod.shape[2], image_size, image_size)
    with torch.no_grad():
        for c, sigma in enumerate(sigmas):
            labels = torch.ones(x_mod.shape[0], device=x_mod.device) * c
            labels = labels.long()
            step_size = step_lr * (sigma / sigmas[-1]) ** 2
           
            for s in range(n_steps_each):
                images.append(x_mod.to('cpu'))
                noise = torch.randn_like(x_mod) * np.sqrt(step_size * 2)
                grad = scorenet(x_mod, labels)

                if quantization:
                    if num_bits == 1:
                        # likelihood_grad = likelihood_score_onebit_diag(y_observe, x_mod, H, noise_var, sigma, diag_values) # this is QCS-SGM
                        likelihood_grad = likelihood_score_onebit_EP(y_observe, x_mod, H, noise_var, sigma, U_common, D_common,NumIter_EP)
                    else:
                        # likelihood_grad = likelihood_score_multibit_diag(y_observe, y_lower, y_upper, x_mod, H, noise_var, sigma, diag_values) # this is QCS-SGM
                        likelihood_grad = likelihood_score_multibit_EP(y_observe, y_lower, y_upper, x_mod, H, noise_var, sigma, U_common, D_common, NumIter_EP)
                else:
                    raise ValueError("quantization is needed")

                if torch.norm(likelihood_grad) > 0:
                    likelihood_scale1 = likelihood_scale*torch.norm(grad)/torch.norm(likelihood_grad)
                else:
                    likelihood_scale1 = 1
                x_mod = x_mod + step_size * (grad + likelihood_scale1 * likelihood_grad) + noise
                print("prior grad: class: {}, step_size: {}, mean {}, max {}".format(c, step_size, grad.abs().mean(),
                                                                         grad.abs().max()))
                print("likelihood grad: class: {}, step_size: {}, mean {}, max {}".format(c, step_size, likelihood_grad.abs().mean(),
                                                                         likelihood_grad.abs().max()))

                print("recovered value: class: {}, step_size: {}, mean {}, max {}".format(c, step_size, x_mod.abs().mean(),
                                                                         x_mod.abs().max()))

        if final_only:
            return [x_mod.to('cpu')]
        else:
            return images

'''
multibits: EM + DDPM
'''
@torch.no_grad()
def anneal_Langevin_dynamics_linearEM_inverse_mulbit_batch_fake(K_inner, T_em, x_mod,y_observe, y_lower, y_upper, num_bits, delta, scorenet, sigmas, H, noise_var, image_size,
                                        n_steps_each=100, step_lr=0.000008, likelihood_scale = 1, quantization = False, NumIter_EP = 3, final_only=False):

    """
    y = Q(Hx + n)
    """
    images = []
    x_mod = (x_mod.view(-1, x_mod.shape[2], image_size, image_size))#initialization for EM

    ''' betas and alphas '''
    scale = 1000 / T
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    betas = torch.linspace(beta_start, beta_end, T).to(x_mod.device)

    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0).to(x_mod.device)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(x_mod.device)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    no_var_start = 4 #good 1: 3.0
    no_var_end = noise_var
    no_var = torch.linspace(no_var_end, no_var_start, T).to(x_mod.device)

    '''
    good initialization, using l1 penalty
    '''
    
    
    '''
    load DDPM model epsilon_theta
    '''
    model_config = load_yaml("/nfs/stak/users/xiebo/week2/EM-diffusion/models/DDPM/model_config.yaml")
    scorenet = create_model(**model_config).to(x_mod.device) #\epsilon_theta
    scorenet.eval()


    '''
    for acc
    '''
    net_pred = SimpleCNN256().to(x_mod.device) 
    ckpt = torch.load(f"{current_file_path.parent}/25_vp.pt", weights_only=True)
    net_pred.load_state_dict(ckpt["net"])
    net_pred.eval()
    c_init = net_pred((x_mod - 0.5)/0.5).argmax()
    C_select = []
    C_select.append(c_init.item())
    print(f"start from time {c_init.item()}")
    print(f"batch size is {x_mod.shape[0]}")
    noise_var = 1.7#1.7 #op1: 1.5#0.07
    with torch.no_grad():
        
        # for c in range(3000):
        for c in range(T-1,-1,-1):
            print(f"iter {c}")
            #noise_var = no_var[c]
            if c > c_init:
                continue
            # if c_init < 6:
            #     break
            labels = torch.ones(x_mod.shape[0], device=x_mod.device) * c
            #labels = torch.tensor(c, device = x_mod.device)
            labels = labels.long()
            T_em = 1
            #step_size = step_lr * (sigma / sigmas[-1]) ** 2
            step_size = step_lr * (betas[c] / betas[0]) ** 2
            #step_size = 0.00003
            for t in range(T_em):
                # E steps
                clean = mat_by_vec_batch(H,x_mod)
                X1 = (y_upper - clean) / noise_var
                X2 = (y_lower - clean) / noise_var
                r_temp= clean - (noise_var/(math.sqrt(2 * torch.pi))) * (trans_phi_mb(X1, X2))

                #M steps
                #same_count = 0
                for l in range(3):
                    temp = torch.matmul(mat_by_vec_batch(H, x_mod) - r_temp, H)
                    temp1 = temp.view(x_mod.shape[0],x_mod.shape[1],x_mod.shape[2],x_mod.shape[3])

                    labels = torch.ones(x_mod.shape[0], device=x_mod.device) * c_init
                    labels = labels.long()
                    
                    model_output = scorenet(x_mod, labels)
                    if model_output.shape[1] == 2 * x_mod.shape[1]:
                        model_output,_ = torch.split(model_output, x_mod.shape[1], dim=1)
                    grad = -model_output/sqrt_one_minus_alphas_cumprod[c]
                    
                    if torch.norm(temp1) > 0:
                        likelihood_scale1 = likelihood_scale*torch.norm(grad)/torch.norm(temp1)
                    else:
                        likelihood_scale1 = 1
                    x_old = x_mod.clone()
                    # likelihood_scale1 = 1
                    x_mod = x_mod - likelihood_scale1 * step_size * temp1 + (1 ** 2) * step_size * grad #+ noise
                    #c_old = c_init
                    c_init = net_pred((x_mod-0.5)/0.5).argmax()
                    # if c_old == c_init:
                    #     same_count += 1
                    #     if same_count > 3:
                    #         break
                    # else:
                    #     same_count = 0
                    C_select.append(c_init.item())
                    print(f"pred time is {c_init}")
                    diff = torch.norm(x_old - x_mod)
                    print(f"iter {c}, and now {l} updates diff is {diff}")
                    # print(f"x mod has NaN is {torch.isnan(x_mod).any()}")
                #noise = torch.randn_like(x_mod) * torch.sqrt((step_lr * (betas[c] / betas[0]) ** 2) * 2)
                #x_mod = x_mod + noise
                
                    images.append(x_mod.to('cpu'))
        for i in range(c_init, -1, -1):
            labels_f = torch.ones(x_mod.shape[0], device=x_mod.device) * i
            labels_f = labels_f.long()
            output = scorenet(x_mod, labels_f)
            if output.shape[1] == 2 * x_mod.shape[1]:
                output,_ = torch.split(output, x_mod.shape[1], dim=1)
            error = output
            x_mod = (x_mod - sqrt_one_minus_alphas_cumprod[c_init] * error)/sqrt_alphas_cumprod[c_init]
            c_init = net_pred((x_mod-0.5)/0.5).argmax()
            print(f"final pred is {c_init}")
            if c_init == 1:
                break
            images.append(x_mod.to('cpu'))
            x_mod = sqrt_alphas_cumprod[c_init] * x_mod + sqrt_one_minus_alphas_cumprod[c_init] * torch.randn_like(x_mod)

                # if c == 0:
                #     for t in range(5):
                #         # E steps
                #         clean = mat_by_vec_batch(H,x_mod)
                #         X1 = (y_upper - clean) / noise_var
                #         X2 = (y_lower - clean) / noise_var
                #         r_temp= clean - (noise_var/(math.sqrt(2 * torch.pi))) * (trans_phi_mb(X1, X2))

                #         #M steps
                #         for l in range(10):
                #             temp = torch.matmul(mat_by_vec_batch(H, x_mod) - r_temp, H)
                #             temp1 = temp.view(x_mod.shape[0],x_mod.shape[1],x_mod.shape[2],x_mod.shape[3])
                            
                #             model_output = scorenet(x_mod, labels)
                #             if model_output.shape[1] == 2 * x_mod.shape[1]:
                #                 model_output,_ = torch.split(model_output, x_mod.shape[1], dim=1)
                #             grad = -model_output/sqrt_one_minus_alphas_cumprod[c]
                            
                #             if torch.norm(temp1) > 0:
                #                 likelihood_scale1 = likelihood_scale*torch.norm(grad)/torch.norm(temp1)
                #             else:
                #                 likelihood_scale1 = 1
                #             x_old = x_mod.clone()
                #             x_mod = x_mod - likelihood_scale1 * step_size * temp1 + (1 ** 2) * step_size * grad #+ noise
                #             c_init = net_pred((x_mod-0.5)/0.5).argmax()
                #             print(f"pred time is {c_init}")                          
                #             images.append(x_mod.to('cpu'))

            # c_init = net_pred((x_mod-0.5)/0.5).argmax()
            # # C_select.append(c_init.item())
            # print(f"pred time is {c_init}")
                #print(f"x_mod shape is {x_mod.shape}")
        # np_select = np.array(C_select)
        # np.save("sel_time.npy",np_select)
        if final_only:
            return [x_mod.to('cpu')]
        else:
            return images

'''
[slow]Annealed Langevine sampling combining with EM algorithm version 2 proposed by me of 1-bits cases (V2)
'''
@torch.no_grad()
def anneal_Langevin_dynamics_linearEM_inverse_onebit_batch(K_inner, T_em, x_mod,y_observe, y_lower, y_upper, num_bits, delta, scorenet, sigmas, H, noise_var, image_size,
                                        n_steps_each=100, step_lr=0.000008, likelihood_scale = 1, quantization = False, NumIter_EP = 3, final_only=False):
    """
    y = Q(Hx + n)
    """
    images = []
    
    x_mod = x_mod.view(-1, x_mod.shape[2], image_size, image_size) #initialization for EM

    print(f"batch size is {x_mod.shape[0]}")
    noise_var = 0.13
    with torch.no_grad():
        B = get_B_batch(y_observe, H)
        for c, sigma in enumerate(sigmas):
            # if c < 2000:
            #     continue
            labels = torch.ones(x_mod.shape[0], device=x_mod.device) * c
            labels = labels.long()
            T_em = 2
            step_size = step_lr * (sigma/sigmas[-1])**2
            print(f"iter {c}")
            for t in range(T_em):
                # E steps
                tt = mat_by_vecB_batch(B,x_mod)
                # tt = torch.clamp(tt, min=0)
                # tt = tt.abs()
                #print(f"H mas is {H.max()} and min is {H.min()}")
                r_temp= mat_by_vec_batch(H,x_mod) + (noise_var/(math.sqrt(2 * torch.pi))) * ((y_observe) * (trans_phi(tt/noise_var)))
                #r_temp= mat_by_vec_batch(H,x_mod) + (ratio/(math.sqrt(2 * torch.pi))) * ((y_observe) * (torch.clamp(trans_phi(tt/ratio), min = 1e-5)))

                #M steps
                noise = torch.randn_like(x_mod) * np.sqrt(step_size * 2)
                for t in range(1):
                    temp = torch.matmul(mat_by_vec_batch(H, x_mod) - r_temp,H)
                    temp1 = temp.view(x_mod.shape[0],x_mod.shape[1],x_mod.shape[2],x_mod.shape[3])
                    grad = scorenet(x_mod, labels)
                    if torch.norm(temp1) > 0:
                        likelihood_scale1 = likelihood_scale*torch.norm(grad)/torch.norm(temp1)
                    else:
                        likelihood_scale1 = 1
                    x_mod = x_mod - likelihood_scale1 * step_size * temp1 + step_size * grad + noise 
                    #x_mod = torch.clamp(x_mod, min = 0, max = 1)
            
                images.append((x_mod).to('cpu'))
            #print(f"x_mod has NaN is {x_mod.isnan().any()}")
        if final_only:
            return [x_mod.to('cpu')]
        else:
            return images

'''
[fast]Annealed Langevine sampling combining with EM algorithm version 2 proposed by me of 1-bits cases (V2)
'''
@torch.no_grad()
def anneal_Langevin_dynamics_linearEM_inverse_onebit_batch_fast(K_inner, T_em, x_mod,y_observe, y_lower, y_upper, num_bits, delta, scorenet, sigmas, H, noise_var, image_size,
                                        n_steps_each=100, step_lr=0.000008, likelihood_scale = 1, quantization = False, NumIter_EP = 3, final_only=False):
    """
    y = Q(Hx + n)
    """
    images = []
    
    x_mod = x_mod.view(-1, x_mod.shape[2], image_size, image_size) #initialization for EM

    '''
    for acc
    '''
    net_pred = SimpleCNN256().to(x_mod.device) 
    ckpt = torch.load(f"{current_file_path.parent}/50.pt")
    net_pred.load_state_dict(ckpt["net"])
    net_pred.eval()
    c_init = net_pred(x_mod).argmax()
    C_select = []
    C_select.append(c_init.item())

    print(f"batch size is {x_mod.shape[0]}")
    noise_var = 0.13
    with torch.no_grad():
        B = get_B_batch(y_observe, H)
        for c, sigma in enumerate(sigmas):
            if c < c_init:
                continue
            labels = torch.ones(x_mod.shape[0], device=x_mod.device) * c
            labels = labels.long()
            T_em = 2
            step_size = step_lr * (sigma/sigmas[-1])**2
            print(f"iter {c}")
            for t in range(T_em):
                # E steps
                tt = mat_by_vecB_batch(B,x_mod)
                r_temp= mat_by_vec_batch(H,x_mod) + (1/(noise_var * math.sqrt(2 * torch.pi))) * ((y_observe) * (trans_phi(tt/noise_var)))

                #M steps
                noise = torch.randn_like(x_mod) * np.sqrt(step_size * 2)
                for t in range(1):
                    temp = torch.matmul(mat_by_vec_batch(H, x_mod) - r_temp,H)
                    temp1 = temp.view(x_mod.shape[0],x_mod.shape[1],x_mod.shape[2],x_mod.shape[3])
                    grad = scorenet(x_mod, labels)
                    if torch.norm(temp1) > 0:
                        likelihood_scale1 = likelihood_scale*torch.norm(grad)/torch.norm(temp1)
                    else:
                        likelihood_scale1 = 1
                    x_mod = x_mod - likelihood_scale1 * step_size * temp1 + step_size * grad + noise 
                    #x_mod = torch.clamp(x_mod, min = 0, max = 1)
            
                images.append((x_mod).to('cpu'))
            c_init = net_pred(x_mod).argmax()
            C_select.append(c_init.item())
            print(f"pred time is {c_init}")
                #print(f"x_mod shape is {x_mod.shape}")
        np_select = np.array(C_select)
        np.save("sel_time.npy",np_select)
        if final_only:
            return [x_mod.to('cpu')]
        else:
            return images


'''
USE HQS or ADMM to solve EM problems
'''
@torch.no_grad()
def anneal_Langevin_dynamics_linearEM_inverse_mulbit_batch(K_inner, T_em, x_mod,y_observe, y_lower, y_upper, num_bits, delta, scorenet, sigmas, H, noise_var, image_size,
                                        n_steps_each=100, step_lr=0.000008, likelihood_scale = 1, quantization = False, NumIter_EP = 3, final_only=False):

    """
    y = Q(Hx + n)
    """
    images = []
    x_mod = (x_mod.view(-1, x_mod.shape[2], image_size, image_size)) #initialization for EM, in N(0,1)
    noise_var_real = 0.05

    ''' betas and alphas '''
    scale = 1000 / T
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    betas = torch.linspace(beta_start, beta_end, T).to(x_mod.device)

    no_var_start = 2.7 #good 1: 3.0
    no_var_end = noise_var
    no_var = 1 * torch.linspace(no_var_end, no_var_start, T).to(x_mod.device)


    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0).to(x_mod.device)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(x_mod.device)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)



    '''paras for DiffPIR'''
    iter_num                = 1000              # set number of iterations
    iter_num_U              = 1                 # set number of inner iterations, default: 1
    skip                    = T//iter_num     # skip interval
    lambda_                 = 1 #8 * math.sqrt(2)               # key parameter lambda
    eta                     = 0.0               # eta for ddim samplingn  
    ddim_sample             = False             # sampling method
    reduced_alpha_cumprod   = torch.div(sqrt_one_minus_alphas_cumprod, sqrt_alphas_cumprod)  
    sigmas_dp = []
    sigma_ks = []
    rhos = []
    model_out_type = 'pred_xstart'

    for i in range(T):
        sigmas_dp.append(reduced_alpha_cumprod[T-1-i])
        if model_out_type == 'pred_xstart':
            sigma_ks.append((sqrt_one_minus_alphas_cumprod[i]/sqrt_alphas_cumprod[i]))
        elif model_out_type == 'pred_x_prev':
            sigma_ks.append(torch.sqrt(betas[i]/alphas[i]))
        rhos.append(lambda_*(no_var[i].item()**2)/(sigma_ks[i]**2))           
    rhos, sigmas_dp, sigma_ks = torch.tensor(rhos).to(x_mod.device), torch.tensor(sigmas).to(x_mod.device), torch.tensor(sigma_ks).to(x_mod.device)

    skip_type = 'uniform'
    if skip_type == 'uniform':
        seq = [i*skip for i in range(iter_num)]
        if skip > 1:
            seq.append(T-1)
    elif skip_type == "quad":
        seq = np.sqrt(np.linspace(0, T**2, iter_num))
        seq = [int(s) for s in list(seq)]
        seq[-1] = seq[-1] - 1
    progress_seq = seq[::(len(seq)//10)]
    progress_seq.append(seq[-1])

    '''
    good initialization, using l1 penalty
    '''
    
    
    '''
    load DDPM model epsilon_theta
    '''
    model_config = load_yaml("/nfs/stak/users/xiebo/week2/EM-diffusion/models/DDPM/model_config.yaml")
    scorenet = create_model(**model_config).to(x_mod.device) #\epsilon_theta
    scorenet.eval()


    '''
    for acc
    '''
    net_pred = SimpleCNN256().to(x_mod.device) 
    ckpt = torch.load(f"{current_file_path.parent}/25_vp.pt", weights_only=True)
    net_pred.load_state_dict(ckpt["net"])
    net_pred.eval()
    c_init = net_pred(x_mod).argmax()
    C_select = []
    C_select.append(c_init.item())
    print(f"start from time {c_init.item()}")
    print(f"batch size is {x_mod.shape[0]}")
    x_init = x_mod.clone()
    with torch.no_grad():
        for c in range(len(seq)-1,-1,-1):
            
            print(f"iter {seq[c]}, and noise var is {no_var[seq[c]].item()}")
            if seq[c] > c_init:
                continue
            # labels = torch.ones(x_mod.shape[0], device=x_mod.device) * seq[c]
            # labels = labels.long()
            
            '''run multiple times to get better results'''
            x_init.copy_(x_mod)
            for em in range(1):
                #predict start
                noise_var = no_var[seq[c]].item()
                labels = torch.ones(x_mod.shape[0], device=x_mod.device) * seq[c]
                labels = labels.long()
                output = scorenet(x_init, labels)
                if output.shape[1] == 2 * x_mod.shape[1]:
                    output,_ = torch.split(output, x_mod.shape[1], dim=1)
                error = output
                x_mod_pred = (x_init - sqrt_one_minus_alphas_cumprod[seq[c]] * error)/sqrt_alphas_cumprod[seq[c]]

                # EM steps
                clean = mat_by_vec_batch(H, x_mod)
                X1 = (y_upper - clean) / noise_var
                X2 = (y_lower - clean) / noise_var
                r_temp= mat_by_vec_batch(H, x_mod) - (noise_var/(math.sqrt(2 * torch.pi))) * (trans_phi_mb(X1, X2))
                '''get the inverse'''
                mu = lambda_/(sigma_ks[seq[c]]**2)
                '''solve the ls problem iteratively'''
                with torch.set_grad_enabled(True):
                    # Initialize x with requires_grad=True so gradients can be calculated
                    x_init.requires_grad_(True) #torch.randn_like(x_mod, requires_grad=True)
                    # Define the learning rate and optimizer
                    learning_rate = 3e-4
                    optimizer = torch.optim.Adam([x_init], lr=learning_rate)
                    # Number of iterations for gradient descent
                    num_iterations = 10000
                    # Gradient descent loop
                    compare = [0,100]
                    for i in range(num_iterations):
                        optimizer.zero_grad()
                        residual_1 = mat_by_vec_batch(H,x_init)- r_temp
                        term_1 = torch.norm(residual_1, p=2) ** 2  # Equivalent to ||Ax - r||_2^2
                        residual_2 = x_init - x_mod_pred #(0.5 * x_init + 0.5) - (0.5 * x_mod_pred + 0.5)
                        term_2 = mu * (noise_var_real**2) * torch.norm(residual_2, p=2) ** 2  # Equivalent to t||x - m||_2^2
                        # Negative because PyTorch optimizers minimize by default
                        objective = term_1 + term_2
                        # old = objective.detach().clone()
                        # Backpropagate to compute gradients
                        objective.backward()
                        # Perform a gradient descent step
                        optimizer.step()
                        # x_init = x_t.detach().clone()
                        compare[i % 2] = objective.item()
                        # Print the value of the objective every 100 iterations
                        if i % 100 == 0:
                            print(f"EM {em}, Iteration {i}: Objective = {objective}")
                            with torch.no_grad():
                                print(f"distance is {torch.norm(x_init - x_mod_pred,p=2)**2}")
                        if abs(compare[0] - compare[1]) < 1e-4:
                            print(f"Converged at iteration {i}")
                            break
                    x_init.detach_().requires_grad_(False)
                    c_init = net_pred(x_init).argmax()
                    print(f"pred time is {c_init}")
                    
                # dist = torch.norm(x_init - x_mod_pred,p=2)**2
                # print(f"x_t and z_t dist is {dist}")
                # if dist < 1e-4:
                #     break
                images.append(0.5 * x_init.to('cpu') + 0.5)
            x_mod.copy_(x_init)

                # x_mod = x_init.detach().clone()
                # c_init = net_pred(x_mod).argmax()
                # C_select.append(c_init.item())
                # print(f"pred time is {c_init}")
                # images.append(x_mod.to('cpu'))
        '''run more times to get better results'''
        # start = c_init
        # for it in range(start, -1, -1):
        #     noise_var = 0.05
        #     print(f"additional iter {it}, and noise var is {noise_var}")
        #     labels = torch.ones(x_mod.shape[0], device=x_mod.device) * seq[it]
        #     labels = labels.long()

        #     #predict start
        #     output = scorenet(x_mod, labels)
        #     if output.shape[1] == 2 * x_mod.shape[1]:
        #         output,_ = torch.split(output, x_mod.shape[1], dim=1)
        #     error = output
        #     x_mod = (x_mod - sqrt_one_minus_alphas_cumprod[seq[it]] * error)/sqrt_alphas_cumprod[seq[it]]
        #     c_init = net_pred(x_mod).argmax()
        #     images.append(x_mod.to('cpu'))
        #     if c_init == 1:
        #         break
        #     x_mod = sqrt_alphas_cumprod[seq[it-1]] * x_mod + sqrt_one_minus_alphas_cumprod[seq[it-1]] * torch.randn_like(x_mod)
        #     #images.append(x_mod.to('cpu'))


        if final_only:
            return [x_mod.to('cpu')]
        else:
            return images





def mat_by_vec(H, v):
    v1 = v.view(v.shape[0],-1,1)
    result = torch.matmul(H,v1)
    result = result.view(v.shape[0],H.shape[0])

    return result


def likelihood_score_onebit_diag(y, x_mod, H, noise_var,gamma,diag_values):
    z = mat_by_vec(H, x_mod)
    phi_z = torch.erfc(-z/torch.sqrt(2*(noise_var + diag_values * gamma**2)))/2
    phi_z = torch.clamp(phi_z, min=1e-6, max=1-1e-6)  # numerical protection
    Gauss_value = 1/torch.sqrt(2*(noise_var + diag_values * gamma**2)*np.pi)*torch.exp(-z**2/2/(noise_var + diag_values * gamma**2))
    temp = mat_by_vec(H.t(), ((1+y)/2/phi_z - (1-y)/2/(1-phi_z))*Gauss_value)
    grad = temp.view(-1, x_mod.shape[1], x_mod.shape[2], x_mod.shape[2])
    return grad

def likelihood_score_multibit_diag(y,y_lower, y_upper, x_mod, H, noise_var,gamma,diag_values):
    z = mat_by_vec(H, x_mod)
    u_tilde = (z - y_upper)/torch.sqrt(noise_var + diag_values * gamma**2)
    l_tilde = (z - y_lower)/torch.sqrt(noise_var + diag_values * gamma**2)

    Gauss_value = (1/np.sqrt(2*np.pi) * (torch.exp(-u_tilde**2/2) - torch.exp(-l_tilde**2/2))/torch.sqrt(noise_var + diag_values * gamma**2))
    Demominator_part = (torch.erfc(-u_tilde/np.sqrt(2))/2 - torch.erfc(-l_tilde/np.sqrt(2))/2)
    Demominator_part = torch.clamp(Demominator_part, min= -1, max=-1e-6)
    temp = mat_by_vec(H.t(), Gauss_value/Demominator_part)

    grad = temp.view(-1, x_mod.shape[1], x_mod.shape[2], x_mod.shape[2])
    return grad


def H(u):
    return 1 / 2 * torch.erfc(u / np.sqrt(2))

Min_value = 1e-6

def DlnH(u):
    ret = -torch.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi) / torch.clip(H(u), Min_value, 1-Min_value)
    torch.nan_to_num(ret, nan=-float(u.cpu().numpy()[0]))
    return ret

def DlnHc(u):
    ret = torch.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi) / torch.clip((1 - H(u)), Min_value, 1-Min_value)
    torch.nan_to_num(ret, nan=-float(u.cpu().numpy()[0]))
    return ret

def DDlnH(u):
    ret = u * torch.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi) / torch.clip(H(u), Min_value, 1-Min_value) - DlnH(u) ** 2
    torch.nan_to_num(ret, nan=-1)
    return ret

def DDlnHc(u):
    ret = -u * torch.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi) /torch.clip((1 - H(u)), Min_value, 1-Min_value) - DlnHc(u) ** 2
    torch.nan_to_num(ret, nan=-1)
    return ret

def phi(x, mu = 0, sigma = 1):
    return torch.erfc(-(x - mu) / sigma / np.sqrt(2)) / 2

def fun_positive(u,l):
    result = (torch.exp(-(u**2/2 - l**2/2)) - 1)/((1/l - 1/l**3 + 3/l**5) - torch.exp(-(u**2/2 - l**2/2))*(1/u - 1/u**3 + 3/u**5))
    return torch.nan_to_num(result, nan=1)

def fun2_positive(u,l): 
    result =  (u*torch.exp(-(u**2/2 - l**2/2)) - l)/((1/l - 1/l**3 + 3/l**5) - torch.exp(-(u**2/2 - l**2/2))*(1/u - 1/u**3 + 3/u**5))
    return torch.nan_to_num(result, nan=1)

def erfcx(x):
    result = torch.special.erfcx(x)
    result = torch.clip(result, 1e-6, 1e6)
    torch.nan_to_num(result, nan=1)   
    return result

def likelihood_score_onebit_EP(y_full, x_mod, H, noise_var, gamma, U_c, D_c, NumIter_EP = 10, damp =0.02):
    z_batch = mat_by_vec(H, x_mod)
    y_batch = y_full

    M = H.shape[0]
    Batch = x_mod.shape[0]

    D = 1/(gamma ** 2 * D_c + noise_var)
    U = U_c

    grad_value = torch.zeros(x_mod.shape).to(x_mod.device)

    for it in range(Batch):
        y = y_batch[it, :].reshape(-1,1)
        b = z_batch[it,:].reshape(-1,1)

        hF = torch.zeros((M, 1)).to(x_mod.device)
        lamF = torch.ones(1).to(x_mod.device)

        for iter in range(NumIter_EP):
            khF = hF
            klamF = lamF

            # Factorized part
            mF_new = hF / lamF - 1 / torch.sqrt(lamF) * ((1 + y) / 2 * DlnH(-torch.sqrt(lamF) * b - hF / torch.sqrt(lamF)) + (1 - y) / 2 * DlnHc(
                -torch.sqrt(lamF) * b - hF / torch.sqrt(lamF)))

            chiF_full = 1 / lamF + 1 / lamF * ((1 + y) / 2 * DDlnH(-torch.sqrt(lamF) * b - hF / torch.sqrt(lamF)) + (1 - y) / 2 * DDlnHc(
                -torch.sqrt(lamF) * b - hF / torch.sqrt(lamF)))

            chiF_new = chiF_full[torch.where(chiF_full>0)].mean()


            # damping
            if iter > 0:
                mF = (1-damp) * mF_new + damp * mF
                chiF= (1 - damp) * chiF_new + damp * chiF
            else:
                mF = mF_new
                chiF = chiF_new

            # Factorized part
            # Separator
            hG_new = mF / chiF - hF
            lamG_new = 1 / chiF - lamF
            lamG_new = max(Min_value, lamG_new)

            # damping
            if iter > 0:
                hG = (1 - damp) * hG_new + damp * hG
                lamG = (1 - damp) * lamG_new + damp * lamG
            else:
                hG = hG_new
                lamG = lamG_new

            # Gaussian part
            G_common = torch.matmul(U, torch.matmul(torch.diag(1 / (lamG + D)), U.t()))
            mG = torch.matmul(G_common, hG)
            chiG_mat = (1 / (lamG + D))
            chiG = chiG_mat[torch.where(chiG_mat>0)].mean()

            # Separator
            hF_new = mG / chiG - hG
            lamF_new = 1 / chiG - lamG

            # damping
            if iter > 0:
                hF = (1 - damp) * hF_new + damp * hF
                lamF = (1 - damp) * lamF_new + damp * lamF
            else:
                hF = hF_new
                lamF = lamF_new


            ERR = abs(hF - khF).mean() + abs(lamF - klamF).mean()
            if ERR < 1.0e-5:
                break
        grad = -torch.sqrt(lamF) * ((1 + y) / 2 * DlnH(-torch.sqrt(lamF) * b - hF / torch.sqrt(lamF)) + (1 - y) / 2 * DlnHc(
            -torch.sqrt(lamF) * b - hF / torch.sqrt(lamF)))
        grad1 = torch.matmul(H.t(), grad)
        grad1 = grad1.reshape(1, x_mod.shape[1], x_mod.shape[2], x_mod.shape[2])
        grad_value[it, :, :, :] = grad1

    return grad_value

def likelihood_score_multibit_EP(y_full, y_lower_full, y_upper_full, x_mod, H, noise_var, gamma, U_c, D_c,
                                 NumIter_EP=10, damp=0.02):
    z_batch = mat_by_vec(H, x_mod)
    y_batch = y_full

    M = H.shape[0]
    Batch = x_mod.shape[0]

    D = 1 / (gamma ** 2 * D_c + noise_var)
    U = U_c

    grad_value = torch.zeros(x_mod.shape).to(x_mod.device)
    
    for it in range(Batch):
        y = y_batch[it, :].reshape(-1, 1)
        b = z_batch[it, :].reshape(-1, 1)

        y_lower = y_lower_full[it, :].reshape(-1, 1)
        y_upper = y_upper_full[it, :].reshape(-1, 1)
        hF = torch.zeros((M, 1)).to(x_mod.device)
        lamF = torch.ones(1).to(x_mod.device)

        for it_ep in range(NumIter_EP):
            khF = hF
            klamF = lamF
            # Factorized part
            u_tilde = - torch.sqrt(lamF) * b - hF / torch.sqrt(lamF) + y_upper * torch.sqrt(lamF)
            l_tilde = - torch.sqrt(lamF) * b - hF / torch.sqrt(lamF) + y_lower * torch.sqrt(lamF)

            mF_new = hF / lamF - 1 / torch.sqrt(lamF * 2 * math.pi) * (
                        torch.exp(-u_tilde ** 2 / 2) - torch.exp(-l_tilde ** 2 / 2)) / torch.clamp(phi(u_tilde) - phi(l_tilde), Min_value, 1 - Min_value)
            chiF_full = 1 / lamF - (u_tilde * torch.exp(-u_tilde ** 2 / 2) - l_tilde * torch.exp(
                -l_tilde ** 2 / 2)) / lamF / np.sqrt(2 * math.pi) / torch.clamp(phi(u_tilde) - phi(l_tilde), Min_value, 1 - Min_value) - (mF_new - hF / lamF) ** 2

            chiF_new = chiF_full[torch.where(chiF_full>0)].mean()
            
            # damping
            if it_ep > 0:
                mF = (1 - damp) * mF_new + damp * mF
                chiF = (1 - damp) * chiF_new + damp * chiF
            else:
                mF = mF_new
                chiF = chiF_new

            # Factorized part
            # Separator
            hG_new = mF / chiF - hF
            lamG_new = 1 / chiF - lamF
            lamG_new = lamG_new.mean()
            lamG_new = max(Min_value, lamG_new)

            # damping
            if it_ep > 0:
                hG = (1 - damp) * hG_new + damp * hG
                lamG = (1 - damp) * lamG_new + damp * lamG
            else:
                hG = hG_new
                lamG = lamG_new

            # Gaussian part
            G_common = torch.matmul(U, torch.matmul(torch.diag(1 / (lamG + D)), U.t()))
            mG = torch.matmul(G_common, hG.float())
            chiG = (torch.diag(G_common)).mean()

            # Separator
            hF_new = mG / chiG - hG
            lamF_new = 1 / chiG - lamG

            # damping
            if it_ep > 0:
                hF = (1 - damp) * hF_new + damp * hF
                lamF = (1 - damp) * lamF_new + damp * lamF
            else:
                hF = hF_new
                lamF = lamF_new

            ERR = abs(hF - khF).mean() + abs(lamF - klamF).mean()
            if ERR < 1.0e-3:
                break
        grad = - torch.sqrt(lamF) / np.sqrt(2 * math.pi) * (
                    torch.exp(-u_tilde ** 2 / 2) - torch.exp(-l_tilde ** 2 / 2)) / torch.clamp(phi(u_tilde) - phi(l_tilde), Min_value, 1 - Min_value)

        grad1 = torch.matmul(H.t(), grad.float())
        grad1 = grad1.reshape(1, x_mod.shape[1], x_mod.shape[2], x_mod.shape[2])
        grad_value[it, :, :, :] = grad1

    return grad_value


@torch.no_grad()
def anneal_Langevin_dynamics_inpainting(x_mod, refer_image, scorenet, sigmas, image_size,
                                        n_steps_each=100, step_lr=0.000008):
    """
    Currently only good for 32x32 images. Assuming the right half is missing.
    """

    images = []

    refer_image = refer_image.unsqueeze(1).expand(-1, x_mod.shape[1], -1, -1, -1)
    refer_image = refer_image.contiguous().view(-1, refer_image.shape[2], image_size, image_size)
    x_mod = x_mod.view(-1, x_mod.shape[2], image_size, image_size)
    cols = image_size // 2
    half_refer_image = refer_image[..., :cols]
    with torch.no_grad():
        for c, sigma in enumerate(sigmas):
            labels = torch.ones(x_mod.shape[0], device=x_mod.device) * c
            labels = labels.long()
            step_size = step_lr * (sigma / sigmas[-1]) ** 2

            for s in range(n_steps_each):
                images.append(x_mod.to('cpu'))
                corrupted_half_image = half_refer_image + torch.randn_like(half_refer_image) * sigma
                x_mod[:, :, :, :cols] = corrupted_half_image
                noise = torch.randn_like(x_mod) * np.sqrt(step_size * 2)
                grad = scorenet(x_mod, labels)
                x_mod = x_mod + step_size * grad + noise
                print("class: {}, step_size: {}, mean {}, max {}".format(c, step_size, grad.abs().mean(),
                                                                         grad.abs().max()))

        return images

@torch.no_grad()
def anneal_Langevin_dynamics_interpolation(x_mod, scorenet, sigmas, n_interpolations, n_steps_each=200, step_lr=0.000008,
                             final_only=False, verbose=False):
    images = []

    n_rows = x_mod.shape[0]

    x_mod = x_mod[:, None, ...].repeat(1, n_interpolations, 1, 1, 1)
    x_mod = x_mod.reshape(-1, *x_mod.shape[2:])

    for c, sigma in enumerate(sigmas):
        labels = torch.ones(x_mod.shape[0], device=x_mod.device) * c
        labels = labels.long()
        step_size = step_lr * (sigma / sigmas[-1]) ** 2
        for s in range(n_steps_each):
            grad = scorenet(x_mod, labels)

            noise_p = torch.randn(n_rows, x_mod.shape[1], x_mod.shape[2], x_mod.shape[3],
                                  device=x_mod.device)
            noise_q = torch.randn(n_rows, x_mod.shape[1], x_mod.shape[2], x_mod.shape[3],
                                  device=x_mod.device)
            angles = torch.linspace(0, np.pi / 2., n_interpolations, device=x_mod.device)

            noise = noise_p[:, None, ...] * torch.cos(angles)[None, :, None, None, None] + \
                        noise_q[:, None, ...] * torch.sin(angles)[None, :, None, None, None]

            noise = noise.reshape(-1, *noise.shape[2:])
            grad_norm = torch.norm(grad.view(grad.shape[0], -1), dim=-1).mean()
            noise_norm = torch.norm(noise.view(noise.shape[0], -1), dim=-1).mean()
            image_norm = torch.norm(x_mod.view(x_mod.shape[0], -1), dim=-1).mean()

            x_mod = x_mod + step_size * grad + noise * np.sqrt(step_size * 2)

            snr = np.sqrt(step_size / 2.) * grad_norm / noise_norm

            if not final_only:
                images.append(x_mod.to('cpu'))
            if verbose:
                print(
                    "level: {}, step_size: {}, image_norm: {}, grad_norm: {}, snr: {}".format(
                        c, step_size, image_norm.item(), grad_norm.item(), snr.item()))


    if final_only:
        return [x_mod.to('cpu')]
    else:
        return images
