<div align="center">

<h1>xLLM</h1>

<p><strong>Efficient LLM training for extra-long contexts.</strong></p>

<p>
  <a href="https://pytorch.org/get-started/locally/"><img src="https://img.shields.io/badge/PyTorch-2.11%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.11+"></a>
  <img src="https://img.shields.io/badge/CUDA-12.8%2B-76B900?logo=nvidia&logoColor=white" alt="CUDA 12.8+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="Apache 2.0 License"></a>
</p>

<p>
  <a href="#highlights">Highlights</a> &nbsp;|&nbsp;
  <a href="#installation">Installation</a> &nbsp;|&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;|&nbsp;
  <a href="#documentation">Documentation</a> &nbsp;|&nbsp;
  <a href="https://github.com/ifm-ai/xllm/issues">Issues</a>
</p>

</div>

xLLM is a PyTorch-based framework for long-context language modeling, with
distributed training, online data preparation, evaluation, and model export
in one repository.

xLLM is the training framework behind [K2 Horizon](https://ifm.ai/k2/), the family of six open models from the Institute of Foundation Models (IFM) at MBZUAI.

[Models](https://huggingface.co/collections/IFM/k2-horizon) | [Technical report (arXiv 2611.21003)](https://arxiv.org/abs/2611.21003) | [Docs](https://docs.ifm.ai) | [Post-training: RL360](https://github.com/ifm-ai/RL360) | [Evaluation: Eval360](https://github.com/ifm-ai/Eval360) | [Data: DATA_NAVIGATOR](https://github.com/ifm-ai/DATA_NAVIGATOR)

K2 Horizon is not related to Kimi K2 from Moonshot AI.

## Highlights

| Area                       | Capabilities                                                                                                                                                                                                                          |
|----------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Model architectures**    | Transformer architectures, with dense, MoE, and MoVA components.                                                                                                                                                                      |
| **Distributed training**   | FSDP1/FSDP2, data parallelism, model parallelism, and context parallelism.                                                                                                                                                            |
| **Efficient computation**  | Custom CUDA kernels, fused blocks, recomputation, and FlashAttention backends. See the H200 benchmarks for [K2 Horizon](examples/benchmark_k2-horizon_h200_20260925.md) and [Llama 3 8B](examples/benchmark_llama3_h200_20260925.md). |
| **Online data pipeline**   | Parallel tokenization, asynchronous preparation, buffered shuffle, and [bestfit packing](xllm/data/README.md#bestfit-packing).                                                                                                        |
| **Training to deployment** | Checkpoint/resume, perplexity and task evaluation, Hugging Face export, and vLLM integration (via [xBridges](https://github.com/ifm-ai/xbridges)).                                                                                                                      |

## Installation

Start with **PyTorch >= 2.11** and **CUDA >= 12.8**. Follow the
[PyTorch installation guide](https://pytorch.org/get-started/locally/) for your
environment before building xLLM.

> Building the native extensions requires a CUDA development environment.
> PyTorch must be installed before installing xLLM: `requirements.txt` does not
> include `torch`, and `setup.py` imports it to build the extensions (hence
> `--no-build-isolation`).

### 1. Install xLLM

```bash
git clone https://github.com/ifm-ai/xllm.git
cd xllm

python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation --config-settings editable_mode=compat
```

### 2. Set Up Attention Backends

Install FlashAttention for the Quick Start below:

```bash
python -m pip install flash-attn --no-build-isolation
```

<details>
<summary><strong>FlashAttention 3 or 4</strong></summary>

Follow the upstream installation instructions for
[FlashAttention 3](https://github.com/Dao-AILab/flash-attention/tree/main?tab=readme-ov-file#flashattention-3-beta-release)
or [FlashAttention 4](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute).
Then select the installed backend before launching training:

```bash
# FlashAttention 3
export ENABLE_FLASH_ATTENTION_3=TRUE

# Alternatively, use FlashAttention 4 instead:
# export ENABLE_FLASH_ATTENTION_4=TRUE
```

</details>

<details>
<summary><strong>xattn: efficient attention modules</strong></summary>

Install [xattn](https://github.com/ifm-ai/xattn) from source.

```bash
git clone https://github.com/ifm-ai/xattn.git
cd xattn

git submodule update --init --recursive
python -m pip install -r requirements-build.txt
python -m pip install --no-build-isolation .
```

The following is the corresponding `xattn` versions.

| `xllm`             | `xattn`            |
|--------------------|--------------------|
| `main` / `nightly` | `main` / `nightly` |
| `1.0.0`            | `1.0.0`            |
| `1.0.1`            | `1.1.1`            |
| `1.0.2`            | `1.1.1`            |
| `1.1.0`            | `1.1.1`            |
| `1.1.1`            | `1.1.1`            |
| `1.2.0`            | `1.2.0`            |

</details>

<details>
<summary><strong>Flash Linear Attention: modules and operators</strong></summary>

Install [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention)
for models using its modules or operators:

```bash
python -m pip install flash-linear-attention
```

</details>

### 3. Add Tokenizer Support

For Hugging Face tokenizers (required for the Quick Start below):

```bash
python -m pip install "transformers[torch]"
```

## Quick Start

Start a short, single-GPU training run with the K2 Horizon 0.9B configuration.
Replace the paths below with a directory containing `*.chunk*.jsonl` text data
and a Hugging Face tokenizer with BOS/EOS tokens. See the
[data format examples](xllm/data/README.md#data-format).

```bash
DATA_DIR=/path/to/text-data
TOKENIZER=/path/to/tokenizer

torchrun --standalone --nproc_per_node=1 train.py \
  --model k2-horizon-0.9B \
  --model.causal_attn_backend flash --model.chunk_size 1024 \
  --data "${DATA_DIR}:1.0:text:text" \
  --tokenizer.type huggingface --tokenizer.path "$TOKENIZER" \
  --dataloader.packing_type bestfit --dataloader.buffer_size 512 \
  --batch_size 1 --seq_len 2048 --dtype bf16 \
  --steps 100 --optim.warmup 10 \
  --log_freq 10 --dump_freq 100 --eval_freq -1 \
  --keep_eval_checkpoints false \
  --dump_dir saved_models/quickstart
```

`batch_size` is per data-parallel rank. Alternatively, set `global_batch_size`,
divisible by the data-parallel size; do not set both. Use a fresh `dump_dir` for
a new run; an existing checkpoint in that directory is resumed automatically.

When changing these values, keep the constraints checked in
[`xllm/config.py`](xllm/config.py):

- `seq_len` must be divisible by `model.chunk_size` (times
  `context_parallel_size` when using context parallelism). The default
  `chunk_size` is 2048; the Quick Start uses 1024 so that `seq_len` 2048 splits
  into two chunks.
- `dump_freq` must be divisible by `log_freq`, and a positive `eval_freq` must be
  divisible by `log_freq`.
- With `keep_eval_checkpoints true` (the default), a positive `eval_freq` must
  also be divisible by `dump_freq`.

### Expert parallelism

`expert_parallel_size` (EP) is the number of GPUs that split the routed experts
of each MoE layer. By default it equals `model_parallel_size` (TP): the TP ranks
of a model replica split the experts. With EP = TP x E_out, E_out consecutive
data-parallel replicas form an expert group and split each TP rank's experts
again, so each GPU holds `model.num_experts / EP` experts, and a token goes once
to each replica holding one of its experts.

- EP > TP needs `model.ddp_backend fsdp2`: the routed experts are sharded on
  their own FSDP2 mesh.
- EP must be a multiple of TP, `model.num_experts` must be divisible by EP, and
  EP / TP must divide the data-parallel size (GPUs / (TP x CP)).
- The model checkpoints and the DCP optimizer states (`dcp_for_optimizer true`)
  have the same keys and shapes at every EP with the same TP, so they load at
  another EP. The non-DCP optimizer files hold each GPU's own experts and load
  only at the EP they were saved at: changing EP on resume needs
  `dcp_for_optimizer true`.
- Full (unsharded) model state dicts are refused with EP > TP.

## Checkpoint Conversion & Serving
Conversion and serving checkpoints of xLLM is supported by [xBridges](https://github.com/ifm-ai/xbridges).

## Documentation

| I want to... | Start here |
| --- | --- |
| **Prepare training data** | [Data loader](xllm/data/README.md): JSONL formats, online tokenization, packing, and resume. |
| **Configure and launch training** | [Experiment scripts](examples/) and [configuration](xllm/config.py); entry point: [train.py](train.py). |
| **Evaluate a model** | [Evaluation guide](xllm/eval/README.md); entry point: [eval.py](eval.py). |
| **Export to Hugging Face** | [Checkpoint conversion](https://github.com/ifm-ai/xbridges/blob/main/xbridges/huggingface/README.md). |
| **Serve with vLLM** | [vLLM integration](https://github.com/ifm-ai/xbridges/blob/main/xbridges/vllm/README.md). |

## Repository Layout

```text
xllm/
  configuration/  Config dataclass and command-line parsing
  csrc/           Custom C++/CUDA kernels
  data/           Online data loading, tokenization, packing, and resume
  models/         Model architectures and fused blocks
  modules/        Attention, expert layers, normalization, and operators
  distributed/    Parallelism and distributed training utilities
  optim/          Optimizers and learning-rate schedulers
  eval/           Evaluation tasks
examples/         Training launch scripts and benchmarks
tests/            Tests and validation utilities
```

## Contributing

Bug reports and focused pull requests are welcome. For runtime issues, include
the relevant configuration, package versions, hardware, and a minimal reproducer.
Include tests for behavior changes.

## Citation

If you use xLLM or K2 Horizon, please cite the technical report:

```bibtex
@misc{k2horizon2026,
  title         = {K2-Horizon: A Frontier Fleet of Open Source Language Models},
  author        = {{K2 Team} and Zhengzhong Liu and Haonan Li and Xuezhe Ma and Alexander Moreno and Subham Sekhar Sahoo and Rupesh Kumar Srivastava and Mikhail Yurochkin and
                   Hadi Abdine and Yash Akhauri and Adharsh Babu and David Bellamy and Jalaj Bhandari and Dani Bouch and Wail Bouhedja and Weili Cao and
                   Ahmad Chamma and Po-Chun Chang and Junlin Chen and Lingjie Chen and Zhoujun Cheng and Kyle Chickering and Ryandito Diandaru and Evan Dufraisse and
                   Chaitanya Dwivedi and Bilal El Bouardi and Desai Fan and Richard Fan and Chengqian Gao and Rifo Ahmad Genadi and Jonathan Geuter and Charles Guille-Escuret and
                   Willis Guo and Dhawal Gupta and Seungwook Han and Tingxu Han and Shibo Hao and Besher Hassan and Guowei He and Ming Shan Hee and
                   Joel Hestness and Yu Huang and Yuan Huang and Haolong Jia and Linghao Jin and Junu Kim and Lingjing Kong and Nurkhan Laiyk and
                   Andrej Leban and Liqun Ma and John Maggs and Amr Mohamed and Mukhesh Narra and Omkar Pangarkar and Aldo Pareja and Khiem Pham and
                   Varad Pimpalkhute and Nikhil Ranjan and Elizaveta Rebrova and Hector Ren and Shaurya Rohatgi and Guokan Shang and Jianshu She and Chufan Shi and
                   Aaryamonvikram Singh and Daria Soboleva and Kartik Sreenivasan and Suqi Sun and Yuekai Sun and Bowen Tan and Liping Tang and Shengkun Tang and
                   Muzi Tao and Mallikarjuna Tupakula and Micah Villmow and Hongyi Wang and Huijuan Wang and Renxi Wang and Yongxin Wang and Yuqi Wang and
                   Zhenting Wang and Shicheng Wen and Yingquan Wu and Anze Xie and Andrew Xing and Matthew Yang and Shuanghai Yu and Kerem Zaman and
                   Zenan Zhai and Hongli Zhan and Xuezhou Zhang and Anshun Asher Zheng and Zhe Zhou and Richard Zhuang and Eric P. Xing},
  year          = {2026},
  eprint        = {2611.21003},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.21003},
}
```

## License

xLLM is released under the [Apache 2.0 License](LICENSE).
