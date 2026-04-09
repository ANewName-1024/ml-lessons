# P4-08：Stable Diffusion 实战

> **时长**：90分钟  
> **目标**：掌握 Stable Diffusion 的使用和微调

---

## 一、Stable Diffusion 架构（15分钟）

```
Stable Diffusion = VAE + UNet + Text Encoder

┌─────────────────────────────────────────────────┐
│  Text Prompt → Text Encoder → 条件向量           │
│                   ↓                              │
│  纯噪声 → UNet(去噪) ← 条件向量                  │
│                   ↓                              │
│              VAE Decoder → 图像                  │
└─────────────────────────────────────────────────┘

关键组件：
1. VAE: 图像 ↔ 潜在空间压缩 (8x 下采样)
2. UNet: 潜在空间去噪
3. Text Encoder: CLIP Text Encoder (冻结)
```

---

## 二、Hugging Face Diffusers（30分钟）

```python
# pip install diffusers transformers accelerate

from diffusers import StableDiffusionPipeline
import torch

# 加载模型
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None  # 禁用安全检查（用于学习）
)

pipe.to("cuda")  # 或 "cpu"

# 基础生成
prompt = "a cute cat sitting on a sofa, photorealistic, 4k"
image = pipe(prompt, num_inference_steps=50, guidance_scale=7.5).images[0]

# 保存
image.save("generated_cat.png")
```

**核心参数解释：**
```python
image = pipe(
    prompt="描述词",
    negative_prompt="不希望出现的内容",  # 负面提示
    num_inference_steps=50,  # 采样步数（越多越精细）
    guidance_scale=7.5,  # 引导强度（7-8.5 常用）
    height=512,  # 输出高度
    width=512,   # 输出宽度
    seed=42  # 随机种子（复现）
)
```

---

## 三、LoRA 加载与使用（20分钟）

```python
# 加载社区 LoRA
pipe.load_lora_weights("path/to/lora_weights")

# 组合多个 LoRA
pipe.load_lora_weights([
    ("path/to/style_lora", 0.5),  # 权重 0.5
    ("path/to/character_lora", 0.8)  # 权重 0.8
])

# 生成
image = pipe("a portrait of person in cyberpunk style").images[0]

# 移除 LoRA
pipe.unload_lora_weights()
```

---

## 四、Custom Pipeline（20分钟）

```python
from diffusers import DiffusionPipeline, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
import torch

class CustomSDPipeline(DiffusionPipeline):
    def __init__(self, unet, text_encoder, vae, tokenizer):
        self.register_modules(unet=unet, text_encoder=text_encoder, vae=vae, tokenizer=tokenizer)
        
    @torch.no_grad()
    def __call__(self, prompt, num_inference_steps=50, guidance_scale=7.5):
        # 文本编码
        text_input = self.tokenizer(prompt, padding="max_length", max_length=77, return_tensors="pt")
        text_embeddings = self.text_encoder(text_input.input_ids.cuda())[0]
        
        # 纯噪声起点
        latents = torch.randn((1, 4, 64, 64), device="cuda")
        
        # 去噪循环
        for t in reversed(range(num_inference_steps)):
            # ... DDPM sampling steps ...
            pass
        
        # VAE 解码
        image = self.vae.decode(latents / 0.18215).sample
        
        return image

# 使用自定义 Pipeline
pipeline = CustomSDPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
pipeline.to("cuda")
```

---

## 五、图像到图像（Img2Img）（15分钟）

```python
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

# 加载原图
init_image = Image.open("sketch.png").convert("RGB").resize((512, 512))

# Img2Img
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

prompt = "a beautiful landscape, photorealistic, 4k"
image = pipe(
    prompt=prompt,
    image=init_image,
    strength=0.75,  # 变换强度（0-1，越高越不像原图）
    guidance_scale=7.5
).images[0]

image.save("landscape.png")
```

---

## 六、ControlNet 控制（10分钟）

```python
# pip install controlnet-aux opencv-python

from controlnet import ControlNetModel
from diffusers import StableDiffusionControlNetPipeline
import cv2

# 加载 ControlNet (Canny Edge)
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny",
    torch_dtype=torch.float16
)

pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16
).to("cuda")

# 提取边缘
image = cv2.imread("pose.png")
canny = cv2.Canny(image, 100, 200)
canny = cv2.cvtColor(canny, cv2.COLOR_GRAY2RGB)

# 生成
result = pipe(
    "a person walking",
    image=canny,
    guidance_scale=7.5
).images[0]
```

---

## 七、Kaggle 练习指引

**推荐资源：**
- [Stable Diffusion Tutorial](https://www.kaggle.com/code/wingthor/stable-diffusion-image-generation)
- [Fine-tune Stable Diffusion](https://www.kaggle.com/code/hysts/stable-diffusion-fine-tuning)

**练习任务：**
1. 使用 Stable Diffusion 生成指定主题的图像
2. 尝试不同的 prompt 和参数组合
3. 使用 LoRA 生成特定风格图像

---

## 八、检查清单

```
□ Stable Diffusion = VAE + UNet + CLIP Text Encoder
□ num_inference_steps：采样步数，越多越精细
□ guidance_scale：引导强度，控制遵循 prompt 程度
□ LoRA：轻量级微调，可组合多个
□ Img2Img：用原图作为起点变换
□ ControlNet：用额外条件控制生成
```

---

## 九、下一课预告

**P4-09：RLHF 与 Alignment 基础**

---

_整理：小爪 🐾_
