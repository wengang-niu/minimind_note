# -*- coding: utf-8 -*-
"""绘制 warmup_ratio（学习率预热）讲解图 → temp/warmup_ratio.png
曲线公式与 MiniMind 代码一致：trainer/trainer_utils.py get_lr()
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 中文字体（阿里巴巴普惠体已在 matplotlib 缓存中注册） ----------
plt.rcParams["font.family"] = ["Alibaba PuHuiTi", "Droid Sans Fallback"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- 参考调色板（light mode, surface #ffffff） ----------
INK      = "#191919"   # 主文字
INK2     = "#666666"   # 次级文字
GRID     = "#e7e7e7"   # 网格线
BASE     = "#c2c2c2"   # 坐标轴
BLUE     = "#257de0"   # 序列1：主曲线
ORANGE   = "#f47230"   # 序列2
AQUA     = "#00b894"   # 序列3
WASH     = "#cce3fd"   # 蓝色最浅阶：warmup 区域底纹

# ---------- 与代码一致的调度公式 ----------
LR_MAX = 5e-4
T = 4000  # total_steps = epochs × 每轮步数


def get_lr(t, warmup_ratio):
    W = max(1, int(warmup_ratio * T)) if warmup_ratio > 0 else 0
    lr = np.where(
        (W > 0) & (t <= W),
        LR_MAX * t / max(W, 1),                              # 预热：线性爬升
        LR_MAX * (0.1 + 0.45 * (1 + np.cos(np.pi * (t - W) / max(1, T - W)))),  # 余弦退火
    )
    return lr, W


# ---------- 画布 ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=170)
fig.subplots_adjust(left=0.075, right=0.975, top=0.80, bottom=0.17, wspace=0.30)

for ax in (ax1, ax2):
    ax.set_facecolor("#ffffff")
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASE)
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=INK2, labelsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

# ================= 左图：调度全貌（ratio = 0.03） =================
RATIO = 0.03
t = np.arange(1, T + 1)
lr, W = get_lr(t, RATIO)

ax1.fill_between(t[t <= W], lr[t <= W], 0, color=WASH, zorder=0)      # warmup 区域底纹
ax1.plot(t, lr, color=BLUE, linewidth=2.2, zorder=2)                   # 主曲线
ax1.plot([W], [LR_MAX], "o", color=BLUE, ms=8, mec="white", mew=1.4, zorder=4)  # 峰值点
ax1.axvline(W, color=INK2, linewidth=1.0, linestyle=(0, (4, 4)), zorder=1)      # warmup 结束线
ax1.axhline(0.1 * LR_MAX, color=INK2, linewidth=1.0, linestyle=(0, (4, 4)), zorder=1)  # 衰减底

# 区域/峰值/底值标注
ax1.annotate("warmup\n120 步", xy=(60, 0.62 * LR_MAX * 60 / W), xytext=(60, 1.18e-4),
             ha="center", fontsize=10, color=INK, zorder=5,
             arrowprops=dict(arrowstyle="-", color=INK2, linewidth=1.0))
ax1.annotate("峰值 = learning_rate = 5e-4", xy=(W, LR_MAX * 1.02), xytext=(1150, 5.18e-4),
             fontsize=10, color=INK,
             arrowprops=dict(arrowstyle="-", color=INK2, linewidth=1.0))
ax1.annotate("衰减底 = 0.1 × lr = 5e-5（训练结束时）", xy=(2500, 0.1 * LR_MAX),
             xytext=(1350, 0.9e-5), fontsize=10, color=INK,
             arrowprops=dict(arrowstyle="-", color=INK2, linewidth=1.0))

ax1.set_xlim(0, T)
ax1.set_ylim(0, 5.5e-4)
ax1.set_xticks([0, 1000, 2000, 3000, 4000])
ax1.set_xlabel("训练步数 step", fontsize=10.5, color=INK2)
ax1.set_ylabel("学习率 lr", fontsize=10.5, color=INK2)
ax1.set_title(f"调度全貌：warmup_ratio = {RATIO}，总步数 T = 4000", fontsize=12.5, color=INK, pad=10)

# ================= 右图：不同 ratio 对比（前 600 步） =================
t2 = np.arange(1, 601)
series = [
    (0.0,  BLUE,   "ratio = 0（默认）\n直接满 lr 起步"),
    (0.01, ORANGE, "ratio = 0.01\n预热 40 步"),
    (0.05, AQUA,   "ratio = 0.05\n预热 200 步"),
]
label_pos = [(28, 5.06e-4), (150, 4.05e-4), (330, 2.55e-4)]
for (r, color, text), (lx, ly) in zip(series, label_pos):
    lr2, W2 = get_lr(t2, r)
    ax2.plot(t2, lr2, color=color, linewidth=2.0, zorder=2)
    ax2.plot([W2 if W2 > 0 else 1], [LR_MAX], "o", color=color, ms=7,
             mec="white", mew=1.4, zorder=4)
    ax2.annotate(text, xy=(W2 if W2 > 0 else 1, LR_MAX * 1.04),
                 xytext=(lx, ly), fontsize=9.5, color=INK,
                 arrowprops=dict(arrowstyle="-", color=INK2, linewidth=1.0))

ax2.annotate("600 步之后三条曲线几乎重合\n——都走同一条余弦退火", xy=(600, 4.85e-4),
             xytext=(350, 0.85e-4), fontsize=9.5, color=INK2,
             arrowprops=dict(arrowstyle="-", color=INK2, linewidth=1.0))

ax2.set_xlim(-35, 600)
ax2.set_ylim(0, 5.5e-4)
ax2.set_xticks([0, 150, 300, 450, 600])
ax2.set_xlabel("训练步数 step（只看开头 600 步）", fontsize=10.5, color=INK2)
ax2.set_title("不同 warmup_ratio 的对比（lr = 5e-4）", fontsize=12.5, color=INK, pad=10)

# ================= 标题与公式说明 =================
fig.suptitle("warmup_ratio：学习率预热占总训练步数的比例", fontsize=16, color=INK, y=0.965)
fig.text(0.5, 0.885,
         "代码位置：trainer/trainer_utils.py  get_lr()（由 train_pretrain.py:29 每个 step 调用）　·　"
         "示例：总步数 T = epochs × 每轮步数 = 4000，learning_rate = 5e-4",
         ha="center", fontsize=10, color=INK2)
fig.text(0.5, 0.055,
         "预热阶段（t ≤ W）：lr = lr_max × t / W　　之后（t > W）：lr = lr_max × ( 0.1 + 0.45 × (1 + cos( π(t - W) / (T - W) )) )　　"
         "其中 W = warmup_ratio × T，曲线最终衰减到 0.1 × lr_max",
         ha="center", fontsize=10, color=INK2)
fig.text(0.5, 0.015,
         "warmup_ratio = 0（默认值）时不预热：学习率从第 1 步就是峰值；训练初期 loss 震荡 / 发散时建议设 0.01~0.05",
         ha="center", fontsize=10, color=INK2)

fig.savefig("/home/root123/workspace/source/minimind_note/temp/warmup_ratio.png",
            facecolor="white")
print("saved: temp/warmup_ratio.png  (W =", W, ")")
