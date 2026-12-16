import torch
from PIL import Image
from diffsynth.utils.data import save_video, VideoData
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
import os

os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True" 
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "torch"
print("正在从全本地硬盘加载你刚刚跑完的 Baseline 散件权重...")

# ====================================================================
# 2. 纯本地绝对路径映射（彻底杜绝联网下载与 Tokenizer 异常）
# ====================================================================
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        # 🌟 指向你本地的 3 大散件物理文件
        ModelConfig(model_id="/srv/workspace/gve/s50060342/DiffSynth-Studio-main/weights/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors", origin_file_pattern=""),
        ModelConfig(model_id="/srv/workspace/gve/s50060342/DiffSynth-Studio-main/weights/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth", origin_file_pattern=""),
        ModelConfig(model_id="/srv/workspace/gve/s50060342/DiffSynth-Studio-main/weights/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth", origin_file_pattern=""),
    ],
    # 🌟 指向我们之前揪出来的那个包含了 4 个关键文件的底层 Google 词表子目录
    tokenizer_config=ModelConfig(model_id="/srv/workspace/gve/s50060342/DiffSynth-Studio-main/weights/Wan2.1-T2V-1.3B/google/umt5-xxl/", origin_file_pattern=""),
)

# ====================================================================
# 3. 注入全新润色的电影级分镜头 Prompt 开始渲染
# ====================================================================
prompt = (
   "动漫风格动态动画。两只可爱的拟人化小喵正在充满活力、色调温暖的客厅沙发上互动。橘猫（A）一脸滑稽、生气的噘着嘴，举起一只毛茸茸的小爪子，开玩笑地朝白猫挥拳，仿佛在说“我揍你！”。毛茸茸的白猫（B）姿态自然放松而深情，闭上亮晶晶的大眼睛，歪着头带着傻乎乎、甜蜜的微笑索吻，完全不受威胁的影响，撅起嘴巴说亲一个。近景电影镜头，捕捉他们搞笑的情感对比，画面充满生机，杰作，细腻的毛发纹理，丝滑的动作。"
)
# 电影纪实摄影风格。一对穿着时尚休闲服的年轻情侣正在舒适的街边咖啡馆里互相挑逗。年轻女子（A）神情生动活跃，一边笑着一边轻快地举起拳头，开玩笑地威胁她的男朋友。年轻男子（B）深情、放松地直接看着她；他轻轻闭上眼睛，撅起嘴，调皮地向前倾身索吻，没有丝毫退缩。温暖的自然阳光，浅景深，背景模糊的街道风景，清晰聚焦于他们生动的面部表情，高度连贯的动作，4k。
negative_prompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

print(">> [RTX 5090] 正在全力拉满全量矩阵计算，首部傲娇猫咪动作大片正在去噪生成中...")

# 5090 显存极大，这里不开启任何 offload，让其在全显存极速通道中狂飙！
video = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    seed=42,       # 固定随机种子，方便后续跟新模型做同种子绝对控制变量对比
    tiled=True,    # 开启分块平铺技术，确保 VAE 解码绝不爆显存
    num_frames=161,  # 默认 5 秒标准长度
    height=480,
    width=832
)

# ====================================================================
# 4. 视频打包输出
# ====================================================================
output_name = "baseline_cat_dialogue1207.mp4"
save_video(video, output_name, fps=15, quality=5)

print(f"🎉 恭喜！原版 Baseline 对比视频已全离线渲染成功：{output_name}")

# # Video-to-video
# video = VideoData("video_1_Wan2.1-T2V-1.3B.mp4", height=480, width=832)
# video = pipe(
#     prompt="纪实摄影风格画面，一只活泼的小狗戴着黑色墨镜在绿茵茵的草地上迅速奔跑。小狗毛色棕黄，戴着黑色墨镜，两只耳朵立起，神情专注而欢快。阳光洒在它身上，使得毛发看上去格外柔软而闪亮。背景是一片开阔的草地，偶尔点缀着几朵野花，远处隐约可见蓝天和几片白云。透视感鲜明，捕捉小狗奔跑时的动感和四周草地的生机。中景侧面移动视角。",
#     negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
#     input_video=video, denoising_strength=0.7,
#     seed=1, tiled=True
# )
# save_video(video, "video_2_Wan2.1-T2V-1.3B.mp4", fps=15, quality=5)
