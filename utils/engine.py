from typing import Tuple
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
def find_nearest(array, value):
    device = array.device
    value = torch.tensor(0.5, device=device)
    _,idx = torch.min(torch.abs(array - value), dim=1)
    #print(f"idx shape is {idx.shape}")
    return idx
def mat_by_vec_batch(H, v):
    v1 = v.view(v.shape[0],-1,1)
    result = torch.matmul(H,v1).view(v.shape[0],H.shape[0])
    return result
def gaussian_cdf(X):
    return 0.5 * (1 + torch.erf(X / torch.sqrt(torch.tensor(2.0))))
def extract(v, i, shape):
    """
    Get the i-th number in v, and the shape of v is mostly (T, ), the shape of i is mostly (batch_size, ).
    equal to [v[index] for index in i]
    """
    out = torch.gather(v, dim = 0, index=i)
    out = out.to(device=i.device, dtype=torch.float32)

    # reshape to (batch_size, 1, 1, 1, 1, ...) for broadcasting purposes.
    out = out.view([i.shape[0]] + [1] * (len(shape) - 1))
    return out

def get_min(x,y,H,rhos,y_upper, y_lower):
    _ = torch.set_grad_enabled(True)
    x = x
    y = y
    H = H
    y_upper = y_upper
    y_lower = y_lower
    rhos = rhos

    xx = x.clone().requires_grad_(False) #10,1,28,28
    result = x.clone().requires_grad_(True)
    yy = y.clone().requires_grad_(False) #10,400
    hh = H.clone().requires_grad_(False) #400, 784
    yy_upper = y_upper.clone().requires_grad_(False) #10 400
    yy_lower = y_lower.clone().requires_grad_(False) #10 400
    #print(f"shapes are {xx.shape, yy.shape, hh.shape, yy_upper.shape, yy_lower.shape}")
    optimizer = torch.optim.Adam([result], lr=0.01)
    
    for i in range(100):
        optimizer.zero_grad()
        tensor = result - xx
        Hx = mat_by_vec_batch(hh, result)
        loss = (torch.sum(gaussian_cdf(yy_upper - Hx) - gaussian_cdf(yy_lower - Hx), dim = 1) + rhos*torch.norm((tensor).view((tensor).size(0), -1), p=2, dim=1)**2).sum()
        loss.backward()
        optimizer.step()
    
    result1 = result.detach()
    return result1

class GaussianDiffusionTrainer(nn.Module):
    def __init__(self, model: nn.Module, beta: Tuple[int, int], T: int):
        super().__init__()
        self.model = model
        self.T = T

        # generate T steps of beta
        self.register_buffer("beta_t", torch.linspace(*beta, T, dtype=torch.float32))

        # calculate the cumulative product of $\alpha$ , named $\bar{\alpha_t}$ in paper
        alpha_t = 1.0 - self.beta_t
        alpha_t_bar = torch.cumprod(alpha_t, dim=0)

        # calculate and store two coefficient of $q(x_t | x_0)$
        self.register_buffer("signal_rate", torch.sqrt(alpha_t_bar))
        self.register_buffer("noise_rate", torch.sqrt(1.0 - alpha_t_bar))

    def forward(self, x_0):
        # get a random training step $t \sim Uniform({1, ..., T})$
        t = torch.randint(self.T, size=(x_0.shape[0],), device=x_0.device)

        # generate $\epsilon \sim N(0, 1)$
        epsilon = torch.randn_like(x_0)

        # predict the noise added from $x_{t-1}$ to $x_t$
        x_t = (extract(self.signal_rate, t, x_0.shape) * x_0 +
               extract(self.noise_rate, t, x_0.shape) * epsilon)
        epsilon_theta = self.model(x_t, t)

        # get the gradient
        loss = F.mse_loss(epsilon_theta, epsilon, reduction="none")
        loss = torch.sum(loss)
        return loss


class DDPMSampler(nn.Module):
    def __init__(self, y_ob, H, y_lower, y_upper, model: nn.Module, beta: Tuple[int, int], T: int):
        super().__init__()
        self.model = model
        self.T = T
        self.y_observe = y_ob
        self.H = H
        self.y_lower = y_lower
        self.y_upper = y_upper

        # generate T steps of beta
        self.register_buffer("beta_t", torch.linspace(*beta, T, dtype=torch.float32))

        # calculate the cumulative product of $\alpha$ , named $\bar{\alpha_t}$ in paper
        alpha_t = 1.0 - self.beta_t
        alpha_t_bar = torch.cumprod(alpha_t, dim=0)
        alpha_t_bar_prev = F.pad(alpha_t_bar[:-1], (1, 0), value=1.0)

        self.register_buffer("alpha", alpha_t)
        self.register_buffer("alpha_bar", alpha_t_bar)
        self.register_buffer("coeff_1", torch.sqrt(1.0 / alpha_t))
        self.register_buffer("coeff_2", self.coeff_1 * (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_t_bar))
        self.register_buffer("posterior_variance", self.beta_t * (1.0 - alpha_t_bar_prev) / (1.0 - alpha_t_bar))

    @torch.no_grad()
    def cal_util(self, x_t, t):
        epsilon_theta = self.model(x_t, t)
        s_theta = - self.model(x_t, t)/torch.sqrt(1 - extract(self.alpha_bar, t, x_t.shape))
        return s_theta

    @torch.no_grad()
    def forward(self, x_t, only_return_x_0: bool = True, interval: int = 1):
        batch = 1
        x = x_t
        device = x.device
        sigmas = []
        sigma_ks = []
        rhos = []
        num_train_timesteps = self.T
        #print(f"training steps are {self.T}") 500
        sqrt_alphas_cumprod = torch.sqrt(self.alpha_bar)
        #print(f"sqrt_alphas_cumprod shape is {sqrt_alphas_cumprod.shape}") 500
        sqrt_1m_alphas_cumprod  = torch.sqrt(1. - self.alpha_bar)
        reduced_alpha_cumprod   = torch.div(sqrt_1m_alphas_cumprod, sqrt_alphas_cumprod)  
        #print(f"reduced_alpha_cumprod shape is {reduced_alpha_cumprod.shape}") 500
        lambda_                 = 1.                # key parameter lambda
        for i in range(num_train_timesteps):
            sigmas.append(reduced_alpha_cumprod[num_train_timesteps-1-i])
            sigma_ks.append(torch.sqrt(self.beta_t[i]/self.alpha[i]))
            rhos.append(lambda_*(max(0.001, 0.1)**2)/(sigma_ks[i]**2))
                    
        rhos, sigmas, sigma_ks = torch.tensor(rhos).to(device), torch.tensor(sigmas).to(device), torch.tensor(sigma_ks).to(device)
        t_start = find_nearest(reduced_alpha_cumprod.repeat(batch,1), 2 * 1) 
        iter_num = 20
        progress = []
        # create sequence of timestep for sampling
        # seq = np.sqrt(np.linspace(0, num_train_timesteps**2, iter_num))
        # seq = [int(s) for s in list(seq)]
        # seq[-1] = seq[-1] - 1
        skip = 1
        iter_num = num_train_timesteps
        seq = [i*skip for i in range(iter_num)]
        iter_num_U = 1
        eta = 0 
        zeta = 1.
        inners = 20
        with tqdm(seq) as time_steps:
            # reverse diffusion for one image from random noise
            for ind, i in enumerate(time_steps):
                curr_sigma = sigmas[i].cpu().numpy()
                # time step associated with the noise level sigmas[i]
                t_i = find_nearest(reduced_alpha_cumprod.repeat(batch,1),curr_sigma)
                # skip iters
                #print(f"t_i shape is {t_i.shape, t_start.shape}")
                comparison = torch.gt(t_i, t_start)
                temp = torch.all(comparison)
                
                if temp:
                    continue
                for u in range(iter_num_U):
                    # --------------------------------
                    # step 1, reverse diffsuion step
                    # --------------------------------
                    x_0 = (1/torch.sqrt(extract(self.alpha_bar, t_i, x.shape))) * (x_t + (1 - extract(self.alpha_bar, t_i, x.shape)) * self.cal_util(x, t_i)) 
                    # --------------------------------
                    # step 2, closed-form solution
                    # --------------------------------
                    # analytic solution
                    if not (seq[ind] == seq[-1]): 
                        # solve sub-problem
                        get_min(x_0,self.y_observe, self.H, rhos[t_i],self.y_upper, self.y_lower)

                    if not (seq[ind] == seq[-1]):
                        # x = sqrt_alphas_cumprod[t_i] * (x) + (sqrt_1m_alphas_cumprod[t_i]) *  torch.randn_like(x) # x = sqrt_alphas_cumprod[t_i] * (x) + (sqrt_1m_alphas_cumprod[t_i]) *  torch.randn_like(x)
                        t_im1 = find_nearest(reduced_alpha_cumprod.repeat(batch,1),sigmas[seq[ind+1]].cpu().numpy())
                        # calculate \hat{\eposilon}
                        eps = (x - sqrt_alphas_cumprod[t_i] * x_0) / sqrt_1m_alphas_cumprod[t_i]
                        eta_sigma = eta * sqrt_1m_alphas_cumprod[t_im1] / sqrt_1m_alphas_cumprod[t_i] * torch.sqrt(self.beta_t[t_i])
                        x = sqrt_alphas_cumprod[t_im1] * x_0 + np.sqrt(1-zeta) * (torch.sqrt(sqrt_1m_alphas_cumprod[t_im1]**2 - eta_sigma**2) * eps \
                                    + eta_sigma * torch.randn_like(x)) + np.sqrt(zeta) * sqrt_1m_alphas_cumprod[t_im1] * torch.randn_like(x_0)
                        
                    # set back to x_t from x_{t-1}
                    # if u < iter_num_U-1 and seq[ind] != seq[-1]:
                    #     # x = torch.sqrt(alphas[t_i]) * x + torch.sqrt(betas[t_i]) * torch.randn_like(x)
                    #     sqrt_alpha_effective = sqrt_alphas_cumprod[t_i] / sqrt_alphas_cumprod[t_im1]
                    #     x = sqrt_alpha_effective * x + torch.sqrt(sqrt_1m_alphas_cumprod[t_i]**2 - \
                    #             sqrt_alpha_effective**2 * sqrt_1m_alphas_cumprod[t_im1]**2) * torch.randn_like(x)
            return x


