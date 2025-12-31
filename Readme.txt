# -----------------------------
#---------------How to install:
# -----------------------------

# install anaconda and Python 3.8 is needed:
wget https://repo.anaconda.com/archive/Anaconda3-2023.03-1-Linux-x86_64.sh
bash Anaconda3-2023.03-1-Linux-x86_64.sh

# creat an environment using the yaml file and activate it:
conda env create -f environment.yml
conda activate diffuser

# install following libraries
pip install portobuf
pip install six

# update conda environment again
conda env update -n diffuser --file environment.yml

# now you need to reduce version of setup tools to install gym 18:
pip install --force-reinstall -v "setuptools==41.0.0"
pip install --force-reinstall -v "gym==0.18.0"
pip install --force-reinstall -v "setuptools==67.8.0"

# get mujoco binary and key for you system: 
wget https://www.roboti.us/download/mujoco200_linux.zip
mkdir .mujoco
unzip mujoco200_linux.zip
mv mujoco200_linux mujoco200
mv mujoco200 ~/.mujoco/
wget https://www.roboti.us/file/mjkey.txt
mv mjkey.txt ~/.mujoco/

# you may need install few linux libraries to compile mujoco:
sudo apt install libosmesa6-dev
pip install --force-reinstall -v "mujoco-py==2.0.2.13"

# make sure to add this path based on you home folder:
export LD_LIBRARY_PATH="/home/nbavarsad/.mujoco/mujoco200/bin"


# -----------------------------
#---------------How to Run:
# -----------------------------

# if you do not pass any argument, the code does not run anything.
# Arguments to pass to the script:
# 1- Selecting environment: medium or umaze
# 2- Enable training the diffusion model: train
# 3- Enable evaluation of the diffusion model: evaluation
# 4- Enable planning with diffusion model: plan
# 5- Enable Visualization during planning: visual

#Sample commands:
$ python my_diffuser.py medium plan visual
$ python my_diffuser.py umaze train evaluation 
$ python my_diffuser.py medium train  plan visual

# model will be saved in ./save_model folder after training 
# visualization plots and total reward will be saved in ./results folder after evaluation or planning


#--------------- Script run:
# 1- for training U-Maze: 4 hour on GPU
# 2- for training Medium: 6 hour on GPU
# 3- for planning with U-Maze without visulization: 50 seconds with GPU
# 4- for planning with Medium without visulization: 50 seconds with GPU
# Note: adding visualization will increase run time


#-----------------------useful links for learning and debug: 
https://nn.labml.ai/diffusion/ddpm/unet.html
https://stanford.edu/~shervine/blog/pytorch-how-to-generate-data-parallel
https://discuss.pytorch.org/t/what-is-the-difference-between-register-buffer-and-register-parameter-of-nn-module/32723
https://www.geeksforgeeks.org/namedtuple-in-python/
https://www.scaler.com/topics/pytorch/how-to-save-a-model-in-pytorch/
https://huggingface.co/blog/annotated-diffusion





