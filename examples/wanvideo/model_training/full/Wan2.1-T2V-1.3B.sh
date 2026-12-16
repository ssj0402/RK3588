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
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1

# 启动纯离线 Full-training 
# 额外追加 --dataloader_num_workers 0 避免多线程争抢单个测试视频导致死锁
accelerate launch examples/wanvideo/model_training/train.py \
  --dataset_base_path data/diffsynth_example_dataset/wanvideo/Wan2.1-T2V-1.3B \
  --dataset_metadata_path data/diffsynth_example_dataset/wanvideo/Wan2.1-T2V-1.3B/metadata.csv \
  --height 480 \
  --width 832 \
  --dataset_repeat 100 \
  --model_id_with_origin_paths "/srv/workspace/gve/s50060342/Wan2.1-main/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors,/srv/workspace/gve/s50060342/Wan2.1-main/Wan2.1-T2V-1.3B:models_t5_umt5-xxl-enc-bf16.pth,/srv/workspace/gve/s50060342/Wan2.1-main/Wan2.1-T2V-1.3B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-T2V-1.3B_full" \
  --trainable_models "dit" \
  --dataloader_num_workers 0