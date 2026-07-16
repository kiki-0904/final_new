## Setup

### Use the provided docker image

We provide a [Docker image](https://drive.google.com/file/d/1JwkpT_m0d1BMV-YAGRSNr_eXgrrvk4rE/view?usp=sharing) with the environment pre-configured, which can be used directly.



### Build from source

We also support building from source, which may require additional configuration time.

```bash
docker run -itd --ipc=host --net=host --gpus=all --name=[name]  [nvcr.io/nvidia/cuda:12.9.1-cudnn-devel-ubuntu22.04](http://nvcr.io/nvidia/cuda:12.9.1-cudnn-devel-ubuntu22.04)

git clone [this repo's code]

curl -LsSf https://astral.sh/uv/install.sh | sh

source $HOME/.local/bin/env

uv venv agent --python 3.12 --seed --managed-python

source agent/bin/activate

cd [code]

export VLLM_USE_PRECOMPILED=1

uv pip install --editable . 
```



## How to use

Example: 

Server:

```bash
vllm serve [model_path] --scheduling-policy agent --memory-policy agent --dtype auto
```

Client:

```bash
vllm agent serve --model [model_path] --agent-data [prompt_data_path] --agent-type [agent_type] --ready-check-timeout-sec 0 --slo-type [slo_type] --request-rate [rate]
```



