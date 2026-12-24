# HuggingFace 自定义模型接入

> 以 MiniMind 为例：自己写模型结构，其余（配置存取、权重保存加载、文本生成）全部复用 transformers 生态。

## 1. 三个基类各管什么

| 基类 | 来源 | 职责 |
|---|---|---|
| `PretrainedConfig` | transformers 库 | 配置的存/读/传：`save_pretrained` `from_pretrained` `to_dict` 等，Auto* 查表靠 `model_type` |
| `PreTrainedModel` | transformers 库 | 模型的存/读：`save_pretrained` `from_pretrained`，内部绑定 `self.config` |
| `GenerationMixin` | transformers 库 | 白送 `.generate()`：贪心/采样/beam search/KV cache 全封装好（约 3900 行） |

命名坑：配置类是 `PretrainedConfig`（t 小写），模型基类是 `PreTrainedModel`（T 大写），HF 历史遗留不一致。

## 2. 最小骨架（TestLLM 模板）

```python
from transformers import PretrainedConfig, PreTrainedModel, GenerationMixin


# 1. 配置类：只管"存/读/传超参"，模型结构参数放这里
class TestLLMConfig(PretrainedConfig):
    model_type = "test_llm"          # 身份标识，Auto* 查表靠它

    def __init__(self, vocab_size, hidden_size, num_layers, **kwargs):
        super().__init__(**kwargs)   # 必调：父类负责 json 存取、未知字段兜底
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers


# 2. 模型类：结构自己写，存取/生成靠继承
class TestLLMForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = TestLLMConfig    # 必写：声明"我的配置类是谁"

    def __init__(self, config):
        super().__init__(config)    # 必写：内部做 self.config = config
        # ↓ 从这里开始是真正属于你的部分：用 config.xxx 搭结构
        self.embed   = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks  = nn.ModuleList([Block(config) for _ in range(config.num_layers)])
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()            # 权重初始化

    def forward(self, input_ids=None, labels=None, **kwargs):
        # ... 你的前向逻辑，训练时自己算 loss
        return CausalLMOutputWithPast(logits=logits, loss=loss)

    # generate() 每个 token 循环时调它拿输入，必写
    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}


# 3. 用法
model = TestLLMForCausalLM(TestLLMConfig(vocab_size=32000, hidden_size=256, num_layers=4))
model.save_pretrained("./out")                                    # 存：config.json + 权重
model = TestLLMForCausalLM.from_pretrained("./out")               # 读：自动装配
model.generate(input_ids, max_new_tokens=64)                      # 生成：GenerationMixin 送的
```

### 必写只有 4 处（少了存取或 generate 就出问题）

| 位置 | 代码 | 作用 |
|---|---|---|
| Config `__init__` | `super().__init__(**kwargs)` | 不调它，json 存取直接废 |
| Config 类体 | `model_type = "test_llm"` | Auto* 查表身份 |
| Model 类体 | `config_class = TestLLMConfig` | 配置↔模型绑定 |
| Model `__init__` | `super().__init__(config)` | 帮你存 `self.config` 等内部状态 |

### 白送的能力（一行没写就有）

`save_pretrained`（config.json + safetensors 一起落盘）、`from_pretrained`（自动读 json → 搭结构 → 灌权重）、`to_dict`/`from_dict`、未知字段不报错兜底。

## 3. MiniMind 的对应关系

```
MiniMindConfig(PretrainedConfig)                 → model/model_minimind.py:10
MiniMindForCausalLM(PreTrainedModel, GenerationMixin)   → model_minimind.py:240
    config_class = MiniMindConfig
```

- 配置只多填了 MiniMind 独有超参：RoPE、MoE、flash_attn 等
- 模型结构超参全部从 `config.xxx` 读（如 `nn.Linear(config.hidden_size, ...)`），换结构只改 json 不改代码
- `base_model_prefix` / `main_input_name` 等是可选项，不写也能跑

## 4. 进阶：注册进 Auto* 生态

```python
TestLLMConfig.register_for_auto_class('AutoConfig')
TestLLMForCausalLM.register_for_auto_class('AutoModelForCausalLM')
model.save_pretrained('./out')   # config.json 里自动写出 auto_map

AutoModelForCausalLM.from_pretrained('./out', trust_remote_code=True)
#                                 ↑ 必须加：类不在 transformers 库内，走 auto_map 远程加载
```

不注册的话，`AutoConfig.from_pretrained` 会报 `model_type not recognized`。

## 5. 为什么用继承而不是自己写

1. **省样板**：光"存成 json 再读回来"就得手写 30+ 行与模型无关的代码
2. **对接口（更关键）**：`PreTrainedModel` 内部只认 `PretrainedConfig` 子类——自己另起炉灶写完一模一样的类也接不进去
3. 换结构不换代码：`MiniMindConfig(num_hidden_layers=8)` → `=24` → `use_moe=True`，训练脚本一行不改