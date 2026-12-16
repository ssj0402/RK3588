# modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --include "wanvideo/Wan2.1-T2V-1.3B/*" --local_dir ./data/diffsynth_example_dataset

# accelerate launch examples/wanvideo/model_training/train.py \
#   --dataset_base_path data/diffsynth_example_dataset/wanvideo/Wan2.1-T2V-1.3B \
#   --dataset_metadata_path data/diffsynth_example_dataset/wanvideo/Wan2.1-T2V-1.3B/metadata.csv \
#   --height 480 \
#   --width 832 \
#   --dataset_repeat 100 \
#   --model_id_with_origin_paths "Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-T2V-1.3B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-T2V-1.3B:Wan2.1_VAE.pth" \
#   --learning_rate 1e-5 \
#   --num_epochs 2 \
#   --remove_prefix_in_ckpt "pipe.dit." \
#   --output_path "./models/train/Wan2.1-T2V-1.3B_full" \
#   --trainable_models "dit"

# ====================================================================
# 强制锁定纯本地离线状态
# ====================================================================

cd /srv/workspace/gve/s50060342/DiffSynth-Studio-main/
export PYTHONPATH="${PWD}:${PYTHONPATH}" 
export CUDA_VISIBLE_DEVICES="0"   # 强行锁死只可见第 0 块 5090 显卡
export DIFFSYNTH_ATTENTION_IMPLEMENTATION="torch"  # 强行让代码直接返回 "torch" 后端，免疫一切编译包报错。
export DIFFSYNTH_SKIP_DOWNLOAD=True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1

# 启动单卡纯离线 Full-training

# 重点注意：--model_paths 内部的 Key 键必须完全省略，由后方通过路径通配符直接映射！
# 如果是本地离线，直接将这三个本地物理文件全量丢进数组，且不带任何自定义 Key 字符串。
accelerate launch --num_processes 1 examples/wanvideo/model_training/train.py \
  --dataset_base_path data/diffsynth_example_dataset/wanvideo/Wan2.1-T2V-1.3B \
  --dataset_metadata_path data/diffsynth_example_dataset/wanvideo/Wan2.1-T2V-1.3B/metadata.csv \
  --height 480 \
  --width 832 \
  --dataset_repeat 100 \
  --model_paths '["/srv/workspace/gve/s50060342/Wan2.1-main/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors", "/srv/workspace/gve/s50060342/Wan2.1-main/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth", "/srv/workspace/gve/s50060342/Wan2.1-main/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"]' \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model.safetensors,Wan-AI/Wan2.1-T2V-1.3B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-T2V-1.3B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-T2V-1.3B_full" \
  --trainable_models "dit" \
  --dataset_num_workers 0 \
  --use_gradient_checkpointing \
  --enable_model_cpu_offload \
  --tokenizer_path "/srv/workspace/gve/s50060342/Wan2.1-main/Wan2.1-T2V-1.3B/google/umt5-xxl"
