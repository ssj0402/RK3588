import torch
from PIL import Image
from diffsynth.utils.data import save_video, VideoData
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from modelscope import dataset_snapshot_download
import os
# ====================================================================
# 1. 核心防护：彻底切断任何联网自检与下载，锁定 5090 原生安全算子
# ====================================================================
os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"   # 🌟 强行跳过内部一切下载自检
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "torch" # 5090 满血安全引擎

print(">> [RTX 5090 VACE 田园新数据集对齐] 正在拼装魔改版结构组件...")

# ====================================================================
# 2. 纯全离线文件路径映射（请根据你服务器的真实文件名微调）
# ====================================================================
vace_model_dir = "/srv/workspace/gve/s50060342/DiffSynth-Studio-main/weights/Wan2.1-VACE-1.3B"

# 精准对齐的离线 VACE 多模态加载大招
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda", 
    redirect_common_files=False,  # 显式关闭文件重定向，逼迫系统百分之百走我们给的硬盘绝对路径

    model_configs=[
        # 1. 加载官方原装 VACE 大文件，DiffSynth 会从中剥离出 DiT 大楼核心
        ModelConfig(model_id=f"{vace_model_dir}/diffusion_pytorch_model.safetensors", origin_file_pattern=""),
        #ModelConfig(model_id="/srv/workspace/gve/s50060342/DiffSynth-Studio-main/models/train/Wan2.1-T2V-1.3B_full/epoch-1.safetensors", origin_file_pattern=""),
        ModelConfig(model_id=f"{vace_model_dir}/models_t5_umt5-xxl-enc-bf16.pth", origin_file_pattern=""),
        ModelConfig(model_id=f"{vace_model_dir}/Wan2.1_VAE.pth", origin_file_pattern=""),
        ModelConfig(model_id=f"{vace_model_dir}/diffusion_pytorch_model.safetensors", origin_file_pattern=""),
    ],
    
    tokenizer_config=ModelConfig(model_id="/srv/workspace/gve/s50060342/DiffSynth-Studio-main/weights/Wan2.1-VACE-1.3B/google/umt5-xxl/", origin_file_pattern=""),
)
pipe.max_sequence_length = 512 
# ====================================================================
# 3. 精准对齐你本地服务器解压出来的真实田园村庄数据资产
# ====================================================================
data_dir = "/srv/workspace/gve/s50060342/DiffSynth-Studio-main/data/diffsynth_example_dataset/wanvideo/Wan2.1-VACE-1.3B"

local_softedge_video = f"{data_dir}/video1_softedge.mp4"

local_reference_image = f"{data_dir}/reference_image.png"

# --------------------------------------------------------------------
# 玩法一：纯深度视频控制 ➔ 视频 (Depth video -> Video)
# --------------------------------------------------------------------
print("正在执行：玩法一（纯深度视频控制）...")
control_video = VideoData(local_softedge_video, height=480, width=832)
video = pipe(
    prompt="纪实摄影风格画面，一个宁静美丽的田园村庄，阳光洒在错落有致的房屋和蜿蜒的小路上，远处的山峦层叠，充满生机与祥和的氛围。中景移动视角。",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    vace_video=control_video, # 线条特征注入
    seed=1, tiled=True,
    # 🌟 显式锁死 5 秒标准帧数与 T5 词表特征的对齐长度，防止减法出现负数！
    num_frames=81    
)
save_video(video, "vace_output_1_depth_control.mp4", fps=15, quality=5)

# --------------------------------------------------------------------
# 玩法二：纯参考图 ➔ 视频 (Reference image -> Video / I2V)
# --------------------------------------------------------------------
print("正在执行：玩法二（纯参考图生视频）...")
video = pipe(
    prompt="纪实摄影风格画面，一个宁静美丽的田园村庄，阳光洒在错落有致的房屋和蜿蜒的小路上，远处的山峦层叠，充满生机与祥和的氛围。中景移动视角。",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量	，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    vace_reference_image=Image.open(local_reference_image).resize((832, 480)), # 静态画面注入
    seed=1, tiled=True,
    # 🌟 显式锁死 5 秒标准帧数与 T5 词表特征的对齐长度，防止减法出现负数！
    num_frames=81    
)
save_video(video, "vace_output_2_image_to_video.mp4", fps=15, quality=5)

# --------------------------------------------------------------------
# 玩法三：深度视频 + 参考图 ➔ 双重完美视频重塑
# --------------------------------------------------------------------
print("正在执行：玩法三（深度与图像双重联合控制）...")
video = pipe(
    prompt="纪实摄影风格画面，一个宁静美丽的田园村庄，阳光洒在错落有致的房屋和蜿蜒的小路上，远处的山峦层叠，充满生机与祥和的氛围。中景移动视角。",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    vace_video=control_video,
    vace_reference_image=Image.open(local_reference_image).resize((832, 480)),
    seed=1, tiled=True,
    # 🌟 显式锁死 5 秒标准帧数与 T5 词表特征的对齐长度，防止减法出现负数！
    num_frames=81    
)
save_video(video, "vace_output_3_dual_control.mp4", fps=15, quality=5)

print("🎉 恭喜！三大魔改新模型 VACE 可控生成视频已全部完美出炉！")


# pipe = WanVideoPipeline.from_pretrained(
#     torch_dtype=torch.bfloat16,
#     device="cuda",
#     model_configs=[
#         ModelConfig(model_id="Wan-AI/Wan2.1-VACE-1.3B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
#         ModelConfig(model_id="Wan-AI/Wan2.1-VACE-1.3B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
#         ModelConfig(model_id="Wan-AI/Wan2.1-VACE-1.3B", origin_file_pattern="Wan2.1_VAE.pth"),
#     ],
#     tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
# )


# dataset_snapshot_download(
#     dataset_id="DiffSynth-Studio/examples_in_diffsynth",
#     local_dir="./",
#     allow_file_pattern=["data/examples/wan/depth_video.mp4", "data/examples/wan/cat_fightning.jpg"]
# )

# # Depth video -> Video，纯深度视频控制
# control_video = VideoData("data/examples/wan/depth_video.mp4", height=480, width=832)
# video = pipe(
#     prompt="两只可爱的橘猫戴上拳击手套，站在一个拳击台上搏斗。",
#     negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
#     vace_video=control_video,
#     seed=1, tiled=True
# )
# save_video(video, "video_1_Wan2.1-VACE-1.3B.mp4", fps=15, quality=5)

# # Reference image -> Video，纯参考图生视频I2V
# video = pipe(
#     prompt="两只可爱的橘猫戴上拳击手套，站在一个拳击台上搏斗。",
#     negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
#     vace_reference_image=Image.open("data/examples/wan/cat_fightning.jpg").resize((832, 480)),
#     seed=1, tiled=True
# )
# save_video(video, "video_2_Wan2.1-VACE-1.3B.mp4", fps=15, quality=5)

# # Depth video + Reference image -> Video，深度视频与参考图的双向多模态强力控制。
# video = pipe(
#     prompt="两只可爱的橘猫戴上拳击手套，站在一个拳击台上搏斗。",
#     negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
#     vace_video=control_video,
#     vace_reference_image=Image.open("data/examples/wan/cat_fightning.jpg").resize((832, 480)),
#     seed=1, tiled=True
# )
# save_video(video, "video_3_Wan2.1-VACE-1.3B.mp4", fps=15, quality=5)
