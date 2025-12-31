# This code is written by Najmeh Nazari Bavarsad
# Description: This code loads maze2d dataset and can train/evaluate diffusion model.
# Version: 1.0.0
# latest modification: june 11, 2023

import sys
import os 
import numpy as np
import torch
import gym
import d4rl
import collections
import torch.nn as nn
import math
import einops
from einops.layers.torch import Rearrange
import torch.nn.functional as F
from collections import namedtuple
Batch = namedtuple('Batch', ['trajectories', 'conditions'])
Trajectories = namedtuple('Trajectories', ['actions', 'observations'])

from pathlib import Path
from torch.optim import Adam
from torchvision.utils import save_image
from torch.utils.data import DataLoader

import time
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tqdm.auto import tqdm
from PIL import Image


# --------- global_params

current_dir = os.getcwd()
print("Current directory path:", current_dir)


maze_type = 1
train_en = False
eval_en = False
plan_en = False
visual_en = False

if len(sys.argv)>1:
    for i in range(1,len(sys.argv)):
        if 'med' in sys.argv[i]:
            maze_type = 0

        if 'pla' in sys.argv[i]:
            plan_en = True

        if 'tra' in sys.argv[i]:
            train_en = True

        if 'eva' in sys.argv[i]:
            eval_en = True

        if 'vis' in sys.argv[i]:
            visual_en = True

print("maze_type ", maze_type)
print("train_en ", train_en)
print("eval_en ", eval_en)
print("plan_en " , plan_en)
print("visual_en " , visual_en)





if maze_type:
    GLB_env = "maze2d-umaze-v1"
    GLB_horizon = 128
    GLB_timestep = 64
    max_epochs = 55
else:
    # medium
    GLB_env = "maze2d-medium-v1"
    GLB_horizon = 256
    GLB_timestep = 128
    max_epochs = 80

GLB_batch_size = 32



# ----------------  APIs

def save_value_as_amendment(file_path, value):
    with open(file_path, 'a') as file:
        file.write(str(value) + '\n')


def generate_gif_from_pngs(png_files, output_filename, duration=200):
    images = []
    for png_file in png_files:
        image = Image.open(png_file)
        images.append(image)

    # Save the images as an animated GIF
    images[0].save(output_filename, save_all=True, append_images=images[1:], optimize=False, duration=duration, loop=0)
    print("GIF is generated :)")



def save_plot_path(fname="plot.png", points=np.array([[1.1, 2.2], [3.3, 4.4]])):
    # create a 2D numpy array where each row represents a 2D point
    #points = np.array([[1.2, 2.3], [3.4, 2.1], [1.6, 3.3], [2.7, 1.6]])

    
    print("generating path plot ...")
    print(points.shape)

    # extract the x and y coordinates
    x = points[:, 0] * 1
    y = points[:, 1] * 1

    if GLB_env == "maze2d-umaze-v1":
        boarder = np.array([[1.5, 0.5], [1.5, 2], [2.5, 2],[2.5, 0.5],[3.5, 0.5], [3.5, 3.2], [0.5, 3.2], [0.5, 0.5],[1.5, 0.5]])
        border_x = boarder[:, 0] * 1
        border_y = boarder[:, 1] * 1

        # plot the additional red line
        plt.plot(border_x, border_y, '-r')  

    # create a color array
    colors = cm.Blues(np.linspace(0.3, 1, len(points)))

    # plot the line
    plt.plot(x, y, '-')

    # plot the points with varying color and fixed size
    plt.scatter(x, y, color=colors, s=10)  # Adjust the 's' parameter for the desired marker size

    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Plot of 2D points')

    # Set the fixed range for X and Y axes
    if GLB_env == "maze2d-umaze-v1":
        plt.xlim(0.3, 3.7)
        plt.ylim(0.4, 3.4)

    plt.grid(True)

    # Save the figure
    plt.savefig(fname)
    #plt.show(block=False)
    plt.close()


# ---------------- D4RL classes -------------------

def atleast_2d(x):
    while x.ndim < 2:
        x = np.expand_dims(x, axis=-1)
    return x

class ReplayBuffer:

    def __init__(self, max_n_episodes, max_path_length, termination_penalty):
        self._dict = {
            'path_lengths': np.zeros(max_n_episodes, dtype=np.int_),
        }
        self._count = 0
        self.max_n_episodes = max_n_episodes
        self.max_path_length = max_path_length
        self.termination_penalty = termination_penalty

    def __repr__(self):
        return '[ datasets/buffer ] Fields:\n' + '\n'.join(
            f'    {key}: {val.shape}'
            for key, val in self.items()
        )

    def __getitem__(self, key):
        return self._dict[key]

    def __setitem__(self, key, val):
        self._dict[key] = val
        self._add_attributes()

    @property
    def n_episodes(self):
        return self._count

    @property
    def n_steps(self):
        return sum(self['path_lengths'])

    def _add_keys(self, path):
        if hasattr(self, 'keys'):
            return
        self.keys = list(path.keys())

    def _add_attributes(self):
        '''
            can access fields with `buffer.observations`
            instead of `buffer['observations']`
        '''
        for key, val in self._dict.items():
            setattr(self, key, val)

    def items(self):
        return {k: v for k, v in self._dict.items()
                if k != 'path_lengths'}.items()
        #return {k: v for k, v in self._dict.items()}.items()

    def _allocate(self, key, array):
        assert key not in self._dict
        dim = array.shape[-1]
        shape = (self.max_n_episodes, self.max_path_length, dim)
        self._dict[key] = np.zeros(shape, dtype=np.float32)
        # print(f'[ utils/mujoco ] Allocated {key} with size {shape}')

    def add_path(self, path):
        path_length = len(path['observations'])
        assert path_length <= self.max_path_length

        ## if first path added, set keys based on contents
        self._add_keys(path)

        ## add tracked keys in path
        for key in self.keys:
            array = atleast_2d(path[key])
            if key not in self._dict: self._allocate(key, array)
            self._dict[key][self._count, :path_length] = array

        ## penalize early termination
        if path['terminals'].any() and self.termination_penalty is not None:
            assert not path['timeouts'].any(), 'Penalized a timeout episode for early termination'
            self._dict['rewards'][self._count, path_length - 1] += self.termination_penalty

        ## record path length
        self._dict['path_lengths'][self._count] = path_length

        ## increment path counter
        self._count += 1

    def truncate_path(self, path_ind, step):
        old = self._dict['path_lengths'][path_ind]
        new = min(step, old)
        self._dict['path_lengths'][path_ind] = new

    def finalize(self):
        ## remove extra slots
        for key in self.keys + ['path_lengths']:
            self._dict[key] = self._dict[key][:self._count]
        self._add_attributes()
        print(f'[ datasets/buffer ] Finalized replay buffer | {self._count} episodes')




# ---------------- D4RL classes -------------------

class DatasetNormalizer:
    # similar to imgae based neural networks that we normalize pixels value to pass them to the model,
    # we should also normalize umaze dataset in order to used them in difussion model

    def __init__(self, dataset, path_lengths=None):


        flattened = {}
        for key, xs in dataset.items():
            assert len(xs) == len(path_lengths)
            flattened[key] = np.concatenate([
                x[:length]
                for x, length in zip(xs, path_lengths)
            ], axis=0)

        dataset = flattened

        print("[NN-normlizer] flattened fields")
        for item in dataset:
            print(item)
            print(dataset[item].shape)
            #print(dataset[item])
            

        self.observation_dim = dataset['observations'].shape[1]
        self.action_dim = dataset['actions'].shape[1]

        print(self.observation_dim)
        print(self.action_dim)



        self.normalizers = {}
        print("[NN-normlizer] normalizers")
        for key, val in dataset.items():
            try:
                self.normalizers[key] = Normalizer(val)
                
                print(key)
                print(self.normalizers[key])
            except:
                print("oops!")


    def __repr__(self):
        string = ''
        for key, normalizer in self.normalizers.items():
            string += f'{key}: {normalizer}]\n'
        return string

    def __call__(self, *args, **kwargs):
        return self.normalize(*args, **kwargs)

    def normalize(self, x, key):
        return self.normalizers[key].normalize(x)

    def unnormalize(self, x, key):
        return self.normalizers[key].unnormalize(x)


class Normalizer:
    '''
        parent class, subclass by defining the `normalize` and `unnormalize` methods
    '''

    def __init__(self, X):
        self.X = X.astype(np.float32)
        self.mins = X.min(axis=0)
        self.maxs = X.max(axis=0)

    def __repr__(self):
        return (
            f'''[ Normalizer ] dim: {self.mins.size}\n    -: '''
            f'''{np.round(self.mins, 2)}\n    +: {np.round(self.maxs, 2)}\n'''
        )

    def __call__(self, x):
        return self.normalize(x)

    def normalize(self, x):
        print("[NN] LimitsNormalizer:normalize")

        x = (x - self.mins) / (self.maxs - self.mins)

        x = 2 * x - 1
        return x

    def unnormalize(self, x, eps=1e-4):

        print("[NN] LimitsNormalizer:unnormalize")
        if x.max() > 1 + eps or x.min() < -1 - eps:

            x = np.clip(x, -1, 1)

        x = (x + 1) / 2.

        return x * (self.maxs - self.mins) + self.mins




#---------------------------------- NN Classes similar to Diffuser architecture

class Downsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Conv1dBlock(nn.Module):

    def __init__(self, inp_channels, out_channels, kernel_size, n_groups=8):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            Rearrange('batch channels horizon -> batch channels 1 horizon'),
            nn.GroupNorm(n_groups, out_channels),
            Rearrange('batch channels 1 horizon -> batch channels horizon'),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class TemporalResidualBlock(nn.Module):

    def __init__(self, inp_channels, out_channels, embed_dim, horizon, kernel_size=5):
        super().__init__()

        self.blocks = nn.ModuleList([
            Conv1dBlock(inp_channels, out_channels, kernel_size),
            Conv1dBlock(out_channels, out_channels, kernel_size),
        ])

        self.time_mlp = nn.Sequential(
            nn.Mish(),
            nn.Linear(embed_dim, out_channels),
            Rearrange('batch t -> batch t 1'),
        )

        self.residual_conv = nn.Conv1d(inp_channels, out_channels, 1) \
            if inp_channels != out_channels else nn.Identity()

    def forward(self, x, t):
        out = self.blocks[0](x) + self.time_mlp(t)
        out = self.blocks[1](out)
        return out + self.residual_conv(x)



class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class TUnet(nn.Module):

    def __init__(self, horizon=GLB_horizon, transition_dim=1, cond_dim=1, dim=32, dim_mults=(1, 4, 8)):
        super().__init__()

        dims = [transition_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))


        time_dim = dim
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(dim),
            nn.Linear(dim, dim * 4),
            nn.Mish(),
            nn.Linear(dim * 4, dim),
        )

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        print(in_out)
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(nn.ModuleList([
                TemporalResidualBlock(dim_in, dim_out, embed_dim=time_dim, horizon=horizon),
                TemporalResidualBlock(dim_out, dim_out, embed_dim=time_dim, horizon=horizon),
                Downsample1d(dim_out) if not is_last else nn.Identity()
            ]))

            if not is_last:
                horizon = horizon // 2

        mid_dim = dims[-1]
        self.mid_block1 = TemporalResidualBlock(mid_dim, mid_dim, embed_dim=time_dim, horizon=horizon)
        self.mid_block2 = TemporalResidualBlock(mid_dim, mid_dim, embed_dim=time_dim, horizon=horizon)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (num_resolutions - 1)

            self.ups.append(nn.ModuleList([
                TemporalResidualBlock(dim_out * 2, dim_in, embed_dim=time_dim, horizon=horizon),
                TemporalResidualBlock(dim_in, dim_in, embed_dim=time_dim, horizon=horizon),
                Upsample1d(dim_in) if not is_last else nn.Identity()
            ]))

            if not is_last:
                horizon = horizon * 2

        self.final_conv = nn.Sequential(
            Conv1dBlock(dim, dim, kernel_size=5),
            nn.Conv1d(dim, transition_dim, 1),
        )

    def forward(self, x, time):

        x = einops.rearrange(x, 'b h t -> b t h')

        t = self.time_mlp(time)
        h = []

        for resnet, resnet2, downsample in self.downs:
            x = resnet(x, t)
            x = resnet2(x, t)
            h.append(x)
            x = downsample(x)

        x = self.mid_block1(x, t)
        x = self.mid_block2(x, t)

        for resnet, resnet2, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, t)
            x = resnet2(x, t)
            x = upsample(x)

        x = self.final_conv(x)

        x = einops.rearrange(x, 'b t h -> b h t')
        return x



# --------------------------- end model class



def create_path(dataset, goal):

    threshold = 0.5

    xy = dataset['observations'][:,:2]
    distances = np.linalg.norm(xy - goal, axis=-1)
    at_goal = distances < threshold
    timeouts = np.zeros_like(dataset['timeouts'])


    timeouts[:-1] = at_goal[:-1] * ~at_goal[1:]

    timeout_steps = np.where(timeouts)[0]
    path_lengths = timeout_steps[1:] - timeout_steps[:-1]


    dataset['timeouts'] = timeouts
    print("[NN-pre] timeouts")
    print(timeouts)

    return dataset





def dataset2sequence(env):

    # this part only run once!
    print("[NN-d4rl] dataset2sequence()")
    dataset = env.get_dataset()


    goal = np.array(env._target)
    dataset = create_path(dataset, goal)

    # dataset now has observations, distance from goal, rewards, terminal states(timeouts), and actions
    for item in dataset:
        print(item)
        print(dataset[item])

    N = dataset['rewards'].shape[0]
    data_ = collections.defaultdict(list)


    print("[NN-d4rl] N: " + str(N))
    
    episode_step = 0
    # in this loop, we conver 10^6 observations point to several episodes. based d4rl on the paper appendix G.
    for i in range(N):
        
        done_bool = bool(dataset['terminals'][i])

        final_timestep = dataset['timeouts'][i]

        for k in dataset:
            if 'metadata' in k: continue
            data_[k].append(dataset[k][i])

        if done_bool or final_timestep:
            #print("[NN-d4rl] done_bool")
            episode_step = 0
            episode_data = {}
            for k in data_:
                episode_data[k] = np.array(data_[k])

            #print("[NN-d4rl] episode_data:")
            # here we calculate the next_observation of each state of episode

            next_observations = episode_data['observations'][1:].copy()
            for key, val in episode_data.items():
                episode_data[key] = val[:-1]
            episode_data['next_observations'] = next_observations

            yield episode_data
            data_ = collections.defaultdict(list)

        episode_step += 1






class MazeDataset(torch.utils.data.Dataset):


    def __init__(self, env_str=GLB_env, horizon=GLB_horizon, max_path_length=40000,
        max_n_episodes=10000, termination_penalty=0, use_padding=False):

        print("[NN-seq] preprocess_fn")

        # loading environment 
        wrapped_env = gym.make(env_str)
        env = wrapped_env.unwrapped
        env.max_episode_steps = wrapped_env._max_episode_steps
        env.name = env_str
        print("[NN] env loaded")

        self.env = env 
        self.horizon = horizon
        self.max_path_length = max_path_length
        self.use_padding = use_padding

        itr = dataset2sequence(env)

        fields = ReplayBuffer(max_n_episodes, max_path_length, termination_penalty)
        for i, episode in enumerate(itr):

            fields.add_path(episode)
        fields.finalize()
        # now every episode of dataset is saved in fields
        
        print("[NN-seq] fields")
        print(fields)
        print(fields['path_lengths'])
        '''
        #printing extra info aout each episode:
        temp = fields['observations'][1][0:275]
        for item in temp:
            print(item)
        print(fields['rewards'][1][0:275])
        print(fields['actions'][1][0:275])
        print(fields['terminals'][1][0:1000])
        print(fields['timeouts'][1][0:1000])
        '''
        
        self.normalizer = DatasetNormalizer(fields, path_lengths=fields['path_lengths'])
       
        #    making indices for sampling 
        indices = []
        for i, path_length in enumerate(fields.path_lengths):
            max_start = min(path_length - 1, self.max_path_length - horizon)
            max_start = min(max_start, path_length - horizon)
            
            for start in range(max_start):
                end = start + horizon
                indices.append((i, start, end))
        indices = np.array(indices)
        self.indices = indices 

        self.observation_dim = fields.observations.shape[-1]
        self.action_dim = fields.actions.shape[-1]
        self.fields = fields
        self.n_episodes = fields.n_episodes
        self.path_lengths = fields.path_lengths

        # we call normalization here, maybe we can shorten it later!
        self.normalize()

        print(self.fields)


    def normalize(self, keys=['observations', 'actions']):

        print("[NN] self norm")
        for key in keys:
            print(key)
            print(self.fields[key].shape)
            array = self.fields[key].reshape(self.n_episodes*self.max_path_length, -1)
            normed = self.normalizer(array, key)
            print(normed.shape)
            print(normed)
            self.fields[f'normed_{key}'] = normed.reshape(self.n_episodes, self.max_path_length, -1)

    def make_indices(self, path_lengths, horizon):

        indices = []
        for i, path_length in enumerate(path_lengths):
            max_start = min(path_length - 1, self.max_path_length - horizon)
            max_start = min(max_start, path_length - horizon)
            
            for start in range(max_start):
                end = start + horizon
                indices.append((i, start, end))
        indices = np.array(indices)
        return indices

    def get_conditions(self, observations):

        #print("[NN]GoalDataset:get_conditions()")
        return {
            0: observations[0],
            self.horizon - 1: observations[-1],
        }

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx, eps=1e-4):
        path_ind, start, end = self.indices[idx]

        observations = self.fields.normed_observations[path_ind, start:end]
        actions = self.fields.normed_actions[path_ind, start:end]

        #print("[NN-seq]getitem observations:\n" + str(observations))
        #print("[NN-seq]getitem actions:\n" + str(actions))

        conditions = self.get_conditions(observations)
        #print("[NN-seq]getitem conditions:\n" + str(conditions))
        trajectories = np.concatenate([actions, observations], axis=-1)
        #print("[NN-seq]getitem conditions:\n" + str(trajectories))
        
        batch = Batch(trajectories, conditions)
        return batch


# ---------------------  Difussion


# ********** Variance schedule
# schedules for the T timesteps
def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


#extract the appropriate t index for a batch of indices
def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


#**************** forward diffusion

# forward diffusion (using the nice property)
def q_sample(x_start, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x_start)

    sqrt_alphas_cumprod_t = extract(sqrt_alphas_cumprod, t, x_start.shape)
    sqrt_one_minus_alphas_cumprod_t = extract(
        sqrt_one_minus_alphas_cumprod, t, x_start.shape
    )

    sample = (sqrt_alphas_cumprod_t * x_start) + (sqrt_one_minus_alphas_cumprod_t * noise)
    #print("q_sample")
    #print(sample)

    return sample


def apply_conditioning(x, conditions, action_dim):

    # condition is a two keys dictionary with end and last values that can simplifies this function
    #print("[apply_conditioning] x_noisy:\n" + str(x))
    #print("[apply_conditioning] x shape:\n" + str(x.shape))
    #print("[apply_conditioning] con:\n" + str(conditions))
    #print("[apply_conditioning] action_dim:\n" + str(action_dim))

    # replace start and goal points of noise with condition
    for t, val in conditions.items():
        #print("[apply_conditioning] t:\n" + str(t))
        #print("[apply_conditioning] val:\n" + str(val))
        x[:, t, action_dim:] = val.clone()

    #print("[apply_conditioning] ret x shape:\n" + str(x.shape))
    #print("[apply_conditioning] return:\n" + str(x))
    return x


def p_losses(denoise_model, x_start, cond, t, noise=None, loss_type="l1"):
    if noise is None:
        noise = torch.randn_like(x_start)

    
    #print("[p_losses] t:\n" + str(t))
    #print("[p_losses] cond:\n" + str(cond))
    
    i = 0
    #print("[p_losses] x_start:\n")
    #print(x_start[0])
    #for xx in x_start:
    #    print("x_i: " + str(i))
    #    print(xx)
    #    i = i + 1
    #cpu_tensor = x_start[0].cpu()
    #points = cpu_tensor.numpy()
    #save_plot_path(fname='path.png',points=points[:,2:4])
    

    x_noisy = q_sample(x_start=x_start, t=t, noise=noise)

    # inforcing the condition on input, similar to composing inpating
    x_noisy = apply_conditioning(x_noisy, cond, 2)

    #cpu_tensor = x_noisy[0].cpu()
    #points = cpu_tensor.numpy()
    #save_plot_path(fname='noise.png',points=points[:,2:4])

    predicted_noise = denoise_model(x_noisy, t)

    predicted_noise = apply_conditioning(predicted_noise, cond, 2)

    #cpu_tensor = predicted_noise[0].cpu()
    #points = cpu_tensor.detach().numpy()
    #save_plot_path(fname='predicted_noise.png',points=points[:,2:4])

    if loss_type == 'l1':
        loss = F.l1_loss(noise, predicted_noise)
    elif loss_type == 'l2':
        loss = F.mse_loss(noise, predicted_noise)
    elif loss_type == "huber":
        loss = F.smooth_l1_loss(noise, predicted_noise)
    else:
        raise NotImplementedError()

    #print("p_losses")
    #print(loss)

    return loss


# ********* sampling

@torch.no_grad()
def p_sample(model, x, t, t_index):
    betas_t = extract(betas, t, x.shape)
    sqrt_one_minus_alphas_cumprod_t = extract(
        sqrt_one_minus_alphas_cumprod, t, x.shape
    )
    sqrt_recip_alphas_t = extract(sqrt_recip_alphas, t, x.shape)
    
    # Equation 11 in the paper
    # Use our model (noise predictor) to predict the mean
    model_mean = sqrt_recip_alphas_t * (
        x - betas_t * model(x, t) / sqrt_one_minus_alphas_cumprod_t
    )

    if t_index == 0:
        return model_mean
    else:
        posterior_variance_t = extract(posterior_variance, t, x.shape)
        noise = torch.randn_like(x)
        # Algorithm 2 line 4:
        return model_mean + torch.sqrt(posterior_variance_t) * noise 

# Algorithm 2 (including returning all images)
@torch.no_grad()
def p_sample_loop(model, shape, cond):
    device = next(model.parameters()).device

    b = shape[0]
    # start from pure noise (for each example in the batch)
    img = torch.randn(shape, device=device)
    img = apply_conditioning(img, cond, 2)
    imgs = []

    print("noise")
    print(img[0])


    for i in tqdm(reversed(range(0, timesteps)), desc='sampling loop time step', total=timesteps):
        img = p_sample(model, img, torch.full((b,), i, device=device, dtype=torch.long), i)
        img = apply_conditioning(img, cond, 2)
        #print("denoise")
        #print(img[0])
        imgs.append(img.cpu().numpy())
    return imgs

@torch.no_grad()
def sample(model, image_size=GLB_horizon, batch_size=GLB_batch_size, channels=6, cond=None):
    return p_sample_loop(model, shape=(batch_size, image_size, channels), cond=cond)




#---------------- end diffusion





#------------------------------------------------------------------------------------
#- -----------------------  Main starts here ----------------------------------------
#------------------------------------------------------------------------------------
#dataset = dataset_config()
dataset = MazeDataset()

# We skip rendering

observation_dim = dataset.observation_dim
action_dim = dataset.action_dim

print("[NN-train.py] observation_dim:")
print(observation_dim)
print("[NN-train.py] action_dim:")
print(action_dim)

#-----------------------------------------------------------------------------#
#------------------------------ model ------------------------------#


model = TUnet(transition_dim=observation_dim + action_dim, cond_dim=observation_dim)

print(model)


print("------------ difussion preparation--------")
timesteps = GLB_timestep # for umaze
#predict epsilon is false!

# define beta schedule
betas = cosine_beta_schedule(timesteps=timesteps)
print(betas)
# define alphas 
alphas = 1. - betas
print(alphas)
alphas_cumprod = torch.cumprod(alphas, axis=0)
print(alphas_cumprod)
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
print(alphas_cumprod_prev)
sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

# calculations for diffusion q(x_t | x_{t-1}) and others
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)

# calculations for posterior q(x_{t-1} | x_t, x_0)
posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
print(posterior_variance)
print(sqrt_one_minus_alphas_cumprod)



#----------------------------------------------------------------------------------------------------------------------------------------
#-------------------------------Training---------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------------------


device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device is: " , device)

def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr

def to_device(x, device=device):
	if torch.is_tensor(x):
		return x.to(device)
	elif type(x) is dict:
		return {k: to_device(v, device) for k, v in x.items()}


def batch_to_device(batch, device=device):
    vals = [to_device(getattr(batch, field), device) for field in batch._fields]
    return type(batch)(*vals)



results_folder = Path(f"./results/{GLB_env}")
results_folder.mkdir(exist_ok = True)


results_folder = Path(f"./save_model/{GLB_env}")
results_folder.mkdir(exist_ok = True)




model.to(device)

optimizer = Adam(model.parameters(), lr=1e-3)


print("-------- data loader")

# Parameters
params = {'batch_size': GLB_batch_size,
          'shuffle': True,
          'num_workers': 1,
          'pin_memory': True}

dataloader = DataLoader(dataset, **params)



if train_en:
    print("----------- Train")

    for epoch in range(max_epochs):
        print("-------- epoch: " + str(epoch))
        start_time = time.time()
        for step, batch in enumerate(dataloader):

            

            optimizer.zero_grad()


            #batch_size = 32 #batch["pixel_values"].shape[0]
            #batch = batch["pixel_values"].to(device)
            batch = batch_to_device(batch, device)

            # Algorithm 1 line 3: sample t uniformally for every example in the batch
            t = torch.randint(0, timesteps, (GLB_batch_size,), device=device).long()

            # 0:trajectoy, 1:cond
            loss = p_losses(model, batch[0], batch[1], t, loss_type="huber")

            if step % 100 == 0:
                print(f"step={step}, Loss:", loss.item(), end="\n", flush=True)

            loss.backward()
            optimizer.step()

            

            if step > 7000: # 5000
                print("Enough steps are used, go next epoch")
                break

        # save model checkpints
        if epoch % 5 == 0:
            PATH = current_dir + f'/save_model/{GLB_env}/my_maze2d_diffuser_{epoch}.pt'
            torch.save(model.state_dict(), PATH)
            print("Model is saved")

        end_time = time.time()
        runtime = end_time - start_time
        print(f"Epoch took {runtime} seconds to run.")

    PATH = current_dir + f'/save_model/{GLB_env}/final_maze2d_diffuser.pt'
    torch.save(model.state_dict(), PATH)
    print("Final model is saved")




#----------------------------------------------------------------------------------------------------------------------------------------
#-------------------------------Evaluation---------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------------------

if eval_en:

    print("------------ Eval")

    # Denoising part


    # load the model
    PATH = current_dir + f'/save_model/{GLB_env}/final_maze2d_diffuser.pt'
    model = TUnet(transition_dim=observation_dim + action_dim, cond_dim=observation_dim)
    model_state_dict = torch.load(PATH) # loading the dictionary object
    model.load_state_dict(model_state_dict) # load_state_dict() function takes a dictionary object, NOT a path to a saved object

    print("Model is loaded!")


    # getting a random conditions for inpainting and denosing evaluation
    batch1 = None
    for step, batch in enumerate(dataloader):
        batch1 = batch
        break
    batch1 = batch_to_device(batch1)
    print("batchis loaded")

    print(batch1[0].shape)
    #print(batch1[1].shape)

    print("cond:\n" + str(batch1[1]))

    print("x_start:\n")
    print(batch1[0][0])

    samples = sample(model, image_size=GLB_horizon, batch_size=32, channels=6, cond=batch1[1])

    print("samples:\n")
    samples = np.array(samples)
    print(samples.shape)
    #print(samples)

    # show a random one
    #random_index = 5
    #plt.imshow(samples[-1][random_index].reshape(image_size, image_size, channels), cmap="gray")

    png_files = []
    for i in range(0,GLB_timestep,4):
        # shape: (64, 32, 128, 6): time, sample, horizon, point
        im = samples[i,0,:,2:4]
        #print(im.shape)

        save_plot_path(fname=current_dir+f'/results/path_t_{i}.png',points=im)
        png_files.append(current_dir+f'/results/path_t_{i}.png')



        #ims.append([im])
        print("timestep: " + str(i),end="\n", flush=True)
    
    output_filename=current_dir+f'/results/animated.gif'
    duration = 100  # Duration between frames in milliseconds
    generate_gif_from_pngs(png_files, output_filename, duration)
        
#-----------------------------






#----------------------------------------------------------------------------------------------------------------------------------------
#-------------------------------Planning---------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------------------


if plan_en:


    print("----------- Planning")


    PATH = current_dir+f'/save_model/{GLB_env}/final_maze2d_diffuser.pt'
    model = TUnet(transition_dim=observation_dim + action_dim, cond_dim=observation_dim)
    model_state_dict = torch.load(PATH) # loading the dictionary object
    model.load_state_dict(model_state_dict) # load_state_dict() function takes a dictionary object, NOT a path to a saved object

    print("Model is loaded!")

    env = dataset.env

    target = env._target
    print("target: \n" + str(target))


    count = 100
    skip_en = True # skip selecting an specific start point
    while True:
        observation = env.reset()
        if (((observation[0]>2.9) and (observation[1]<1.1)) or (count==0) or skip_en):
            print("observation: " + str(observation))
            break
        count = count -1


    cond = { 0: observation, GLB_horizon-1: np.array([*target, 0, 0]), }
    print("cond: \n" + str(cond))


    png_files = []
    so_far_path = []

    total_reward = 0


    # --------- getting noise with condition applied

    # normalize to be used in Neural network
    for item in cond:
        cond[item] = dataset.normalizer.normalize(cond[item],'observations')
        cond[item] = (torch.from_numpy(cond[item])).to(device)

    
    print("\cond after transfer:\n")
    print(cond)

    # --------------- runing the reverse diffusion process ...
    print("Call sample...")
    samples = sample(model, image_size=GLB_horizon, batch_size=1, channels=6, cond=cond) 

    print("samples after sample: \n" + str(samples[-1]))
    samples = np.array(samples[-1])


    norm_obser = samples[:, :, 2:]
    observations = dataset.normalizer.unnormalize(norm_obser, 'observations')

    # sequence is generated!
    sequence = observations[0]
    print("sequence: \n" + str(sequence))



    for t in range(env.max_episode_steps):

        state = env.state_vector().copy()

        if t < len(sequence) - 1:
            next_point = sequence[t+1]
        else:
            next_point = sequence[-1].copy()
            next_point[2:] = 0

        # calcualte action based on current state and next point
        action = next_point[:2] - state[:2] + (next_point[2:] - state[2:])

        # get reward from env
        next_observation, reward, terminal, nop = env.step(action)
        
        # calculate total reward
        total_reward = total_reward + reward

        # save for plot
        so_far_path.append(next_observation.copy())

        if t % 200 == 0:
            print("timestep: " + str(t),end="\n", flush=True)
            print("t: ", t, " reward: ", reward, " total reward: " , total_reward)

            if visual_en:
                im = np.array(so_far_path)[:,:2]
                #print(im.shape)
                save_plot_path(fname=current_dir+f'/results/{GLB_env}/p_path_t_{t}.png',points=im)
                png_files.append(current_dir+f'/results/{GLB_env}/p_path_t_{t}.png')


        # generate gif
        if (t==(env.max_episode_steps-1)) and visual_en:
            output_filename=current_dir+f'/results/{GLB_env}/p_animated.gif'
            duration = 100  # Duration between frames in milliseconds
            generate_gif_from_pngs(png_files, output_filename, duration)
        

    print("Done! total reward: ", total_reward)
    save_value_as_amendment(current_dir+f'/results/{GLB_env}/total_rewards.txt', total_reward)




