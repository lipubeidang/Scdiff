# PRIDGE 与 NSR 设计及实现说明

本文档只讨论 PRIDGE 和 NSR 两个模块本身，重点说明它们在 NsDiff 中分别解决什么问题、为什么采用当前结构、训练样本如何构造、损失如何定义，以及推理时怎样嵌入反向扩散链。

## 1. 两个模块在 NsDiff 中的位置

NsDiff 主体包含三个预测部件：

1. 条件均值模型 f_phi(X)；
2. 条件方差模型 g_psi(X)；
3. 条件扩散 denoiser D_theta(X,Y_t,f,g,t)。

统一记号：

- X ∈ R^(B×Tx×C)：历史输入；
- Y0 ∈ R^(B×H×C)：真实未来；
- f=f_phi(X)：条件先验均值；
- g=g_psi(X)>0：条件先验方差；
- Y_t：第 t 个扩散状态；
- S：扩散步数；
- K：ensemble member 数。

加入模块后的数据流为：

~~~text
历史 X
  ├── f_phi(X) ──> f
  ├── g_psi(X) ──> g
  │
  └── 从 N(f,g) 采样
            │
         PRIDGE        只在反向链入口执行一次
            │
       Y_(S-1)^bridge
            │
     denoiser + NSR     在反向链每一步修正 response
            │
      ensemble forecast
~~~

两者职责不同：

| 模块 | 作用位置 | 主要问题 |
|---|---|---|
| PRIDGE | 反向链开始前 | 训练终端分布与推理先验分布不一致 |
| NSR | 反向链内部 | 自由运行状态偏离训练状态后，denoiser response 发生偏差 |

## 2. NsDiff 的状态公式

### 2.1 条件先验

主体模型建立条件 Gaussian prior：

~~~math
p(Y_T|X)=\mathcal N(f_\phi(X),g_\psi(X)).
~~~

原始推理起点：

~~~math
Y_{prior}=f+\sqrt g\odot Z,
\qquad Z\sim\mathcal N(0,I).
~~~

### 2.2 有限步前向状态

训练中的第 t 个状态为：

~~~math
Y_t=\sqrt{\bar\alpha_t}Y_0+
(1-\sqrt{\bar\alpha_t})f+\xi_t.
~~~

当前主要配置使用 use_sigma_y0=False，因此：

~~~math
\xi_t\sim\mathcal N(0,\bar\beta_t g).
~~~

只有当扩散步数足够多并且 bar_alpha_T 接近零时，前向终端分布才接近 N(f,g)。有限步终端仍保留：

~~~math
\sqrt{\bar\alpha_T}(Y_0-f).
~~~

所以训练期间 denoiser 在终端附近看到的状态，与推理时从 N(f,g) 直接抽到的状态并不完全相同。

### 2.3 Clean-state response

Denoiser 输出：

~~~math
(\epsilon_\theta,\sigma_\theta)
=D_\theta(X,Y_t,f,g,t).
~~~

代码将 epsilon response 还原成 clean-state estimate：

~~~math
\hat Y_{0,t}=
\frac{Y_t-(1-\sqrt{\bar\alpha_t})f
-\epsilon_\theta\sqrt{\bar\beta_tg}}
{\sqrt{\bar\alpha_t}}.
~~~

反向 posterior mean 使用：

~~~math
\mu_{t-1}=\gamma_0\hat Y_{0,t}
+\gamma_1Y_t+\gamma_2f.
~~~

因此，Y_t 的分布偏差会先影响 epsilon_theta，再影响 hat Y_0,t，最后通过 posterior mean 传播到所有后续步骤。

## 3. PRIDGE：Prior Terminal Bridge

### 3.1 设计目标

训练终端状态来自：

~~~math
Y_T^{train}\sim q(Y_T|Y_0,X).
~~~

推理起点原本来自：

~~~math
Y_T^{infer}\sim\mathcal N(f,g).
~~~

有限步情况下，两者的均值、方差以及 horizon 相关结构可能不同。PRIDGE 学习条件 transport：

~~~math
B_\omega:(Y_{prior},f,g)\mapsto Y_T^{bridge},
~~~

使 bridge 输出样本集合更接近训练终端样本集合。

PRIDGE 不预测最终未来，只负责把 reverse chain 送到更合适的入口状态。

### 3.2 输入设计

输入沿通道维拼接：

~~~math
U_T=[Y_{prior},f,\sqrt g]
\in\mathbb R^{B\times H\times 3C}.
~~~

三个输入分别表示：

- Y_prior：当前 ensemble member 的随机 realization；
- f：条件位置中心；
- sqrt(g)：每个 horizon/channel 的局部不确定尺度。

加入 f 后，网络可以识别 prior sample 相对条件中心的方向；加入 sqrt(g) 后，同一个标准化 correction 能适配量纲和不确定性不同的变量。

### 3.3 网络结构

PRIDGE 沿预测 horizon 使用一维卷积：

~~~text
Input [B,H,3C]
Transpose -> [B,3C,H]

Conv1d(3C -> 64, kernel=3, padding=1)
SiLU
Conv1d(64 -> 64, kernel=3, padding=1)
SiLU
Conv1d(64 -> C, kernel=3, padding=1)

Transpose -> [B,H,C]
~~~

使用时间卷积而不是逐点 MLP，是因为 terminal mismatch 可能包含局部趋势、周期边缘和相邻预测步的相关结构。

### 3.4 有界残差参数化

网络先输出 raw residual：

~~~math
R_T=h_\omega(Y_{prior},f,\sqrt g).
~~~

再得到：

~~~math
\Delta_T=\sqrt g\odot\tanh(R_T),
~~~

~~~math
Y_T^{bridge}=Y_{prior}+\Delta_T.
~~~

该设计包含四个约束：

1. Residual identity：只校正 prior sample，不重新生成整个状态；
2. Scale awareness：修正幅度随 sqrt(g) 自适应；
3. Bounded transport：标准化修正被 tanh 限制；
4. Member preservation：每个 prior realization 独立通过 bridge，保留 ensemble 差异。

最后一层卷积零初始化，所以初始状态严格满足：

~~~math
\Delta_T=0,\qquad Y_T^{bridge}=Y_{prior}.
~~~

未训练 PRIDGE 因此严格退化为原始 NsDiff。

### 3.5 Terminal 模式

先采样 prior state：

~~~math
Y_{prior}=f+\sqrt g\odot Z_p.
~~~

再使用真实未来构造训练终端 target：

~~~math
Y_T^{target}=\sqrt{\bar\alpha_T}Y_0+
(1-\sqrt{\bar\alpha_T})f+
\sqrt{\bar\beta_Tg}\odot Z_q.
~~~

Terminal loss：

~~~math
L_{terminal}=
\|B_\omega(Y_{prior},f,g)-Y_T^{target}\|_2^2.
~~~

它简单稳定，但把两个随机样本当作一一对应 target，容易鼓励输出向平均位置收缩。

### 3.6 Distributional 模式

对每个 case 生成 M 个 bridge samples 和 M 个 terminal targets：

~~~math
P=\{B_\omega(Y_{prior}^{(i)},f,g)\}_{i=1}^{M},
~~~

~~~math
Q=\{Y_T^{target,(j)}\}_{j=1}^{M}.
~~~

把 H×C 展平为 D 维后，使用 energy distance：

~~~math
L_{energy}=
2\mathbb E_{P,Q}\frac{\|P-Q\|_2}{\sqrt D}
-\mathbb E_{P,P'}\frac{\|P-P'\|_2}{\sqrt D}
-\mathbb E_{Q,Q'}\frac{\|Q-Q'\|_2}{\sqrt D}.
~~~

第一项要求 bridge samples 接近 target 集合；后两项约束两个集合内部的离散程度，避免只匹配均值。

再加入矩匹配：

~~~math
L_{moment}=\|\mu_P-\mu_Q\|_2^2+
\|\sigma_P-\sigma_Q\|_2^2.
~~~

最终：

~~~math
L_{PRIDGE}=L_{energy}+0.1L_{moment},
~~~

~~~math
L=L_{DSM}+\lambda_bL_{PRIDGE}.
~~~

Distributional 模式的核心是匹配样本集合，而不是强迫第 i 个 prior sample 对应第 i 个 terminal sample。

### 3.7 梯度边界

启用 detach_prior 后：

~~~text
L_DSM       -> 更新 denoiser、f_phi、g_psi
L_PRIDGE    -> 主要更新 PriorTerminalBridge
~~~

构造 bridge input 和 target 时截断到 f、g 的梯度，可以避免主体 prior 网络为了辅助 bridge loss 改变自身预测语义。

### 3.8 推理

PRIDGE 在每个 ensemble member 上执行一次：

~~~python
z = randn_like(f)
y_prior = f + sqrt(g) * z
y_state = pridge(y_prior, f, g)
~~~

之后 y_state 作为 t=S-1 的状态进入普通 reverse chain。

### 3.9 能力边界

PRIDGE 能修正起点分布，但不能直接解决：

- 后续 learned posterior 的误差累积；
- denoiser 在 free-running state 上的 response bias；
- 最终 ensemble dispersion 过宽或过窄；
- 条件均值模型本身的长期预测偏差。

这些边界解释了为什么还需要 NSR。

## 4. NSR：Reverse Exposure-Response Alignment

### 4.1 设计目标

训练 denoiser 时：

~~~math
Y_t^{exact}\sim q(Y_t|Y_0,X).
~~~

推理时：

~~~math
Y_t^{rollout}\sim p_\theta(Y_t|X).
~~~

rollout state 由此前预测递归生成，即使起点正确，也会逐步偏离训练 state manifold。

NSR 不直接学习整个 state difference：

~~~math
Y_t^{exact}-Y_t^{rollout}.
~~~

它学习 frozen denoiser 在两类状态上的 clean response gap：

~~~math
\hat Y_0(Y_t^{exact})-
\hat Y_0(Y_t^{rollout}).
~~~

原因是 state difference 同时包含 diffusion noise、有效 ensemble randomness 和模型误差。直接投影 state 容易把有用随机性一起消除；修正 response 更聚焦于“偏离训练流形后 denoiser 多产生的误差”。

### 4.2 冻结主体网络

训练 NSR 时冻结：

~~~text
f_phi
g_psi
diffusion denoiser
PRIDGE（如果存在）
~~~

只更新 ExposureResponseAdapter。NSR 因此是固定主体之上的 error corrector，而不是第二个 forecast backbone。

### 4.3 两条耦合链

每个训练 case 同时维护：

1. exact_state：使用真实 Y0 的解析 forward/posterior 链；
2. rollout_state：使用 frozen denoiser 和当前 adapter 的自由运行链。

默认令两条链从同一个 exact terminal state 开始：

~~~math
Y_T^{exact}=Y_T^{rollout}.
~~~

这样 target 隔离的是反向链内部 exposure bias，而不是 PRIDGE 负责的 terminal mismatch。

### 4.4 Exact 链更新

Exact 链知道真实 endpoint：

~~~math
\mu_{t-1}^{exact}=
\gamma_0Y_0+\gamma_1Y_t^{exact}+\gamma_2f,
~~~

~~~math
Y_{t-1}^{exact}=
\mu_{t-1}^{exact}+\sqrt{\tilde\Sigma_t}\odot Z_t.
~~~

### 4.5 Rollout 链更新

Rollout 链先得到 raw clean response：

~~~math
\hat Y_{0,t}^{raw}=R_\theta(Y_t^{rollout}).
~~~

加入 adapter correction：

~~~math
\hat Y_{0,t}^{corrected}=
\hat Y_{0,t}^{raw}+
\lambda_{NSR}\Delta\hat Y_{0,t}.
~~~

再进入 learned posterior：

~~~math
\mu_{t-1}^{rollout}=
\gamma_0\hat Y_{0,t}^{corrected}
+\gamma_1Y_t^{rollout}+\gamma_2f,
~~~

~~~math
Y_{t-1}^{rollout}=
\mu_{t-1}^{rollout}+
\sqrt{\sigma_{\theta,t}}\odot Z_t.
~~~

Exact 与 rollout 链在同一步使用同一个 Z_t。Common-random-number coupling 降低 target 方差，使两条链的差异主要来自 posterior mean 和 variance，而不是随机方向不同。

### 4.6 Response target

同一个 frozen denoiser分别处理两类状态：

~~~math
\hat Y_{0,t}^{exact}=R_\theta(Y_t^{exact}),
~~~

~~~math
\hat Y_{0,t}^{rollout}=R_\theta(Y_t^{rollout}).
~~~

默认监督 target：

~~~math
r_t^*=clip\left(
\frac{\hat Y_{0,t}^{exact}-
\hat Y_{0,t}^{rollout}}{\sqrt g},
-r_{max},r_{max}
\right).
~~~

使用 sqrt(g) 归一化可以：

1. 消除通道量纲差异；
2. 把 correction 表示为条件标准差倍数；
3. 让高不确定区域允许更大原量纲修正；
4. 让低不确定区域保持保守。

另一种 truth target 是：

~~~math
r_{truth}^*=clip\left(
\frac{Y_0-\hat Y_{0,t}^{rollout}}{\sqrt g}
\right).
~~~

但 response target 更符合模块定位：只纠正 rollout state 引起的额外 denoiser error，不把 NSR 训练成新的 future predictor。

### 4.7 Adapter 特征

NSR 构造：

~~~math
F_t=[
(Y_t-f)/\sqrt g,
(\hat Y_{0,t}^{raw}-f)/\sqrt g,
\tanh(\epsilon_\theta/4),
(\hat Y_{0,t}^{raw}-\hat Y_{0,t+1}^{used})/\sqrt g,
(A_{hist}-f)/\sqrt g,
\tanh(\log\sqrt g),
t/(S-1)
].
~~~

其中 A_hist 是由最近历史线性趋势外推得到的 horizon anchor。

| 特征 | 设计作用 |
|---|---|
| state 相对 prior | 描述 trajectory 在条件状态空间的位置 |
| raw x0 相对 prior | 描述当前 endpoint response 的偏移 |
| epsilon response | 表示 denoiser 如何解释当前噪声 |
| 相邻 x0 不一致 | 捕获 reverse trajectory 跳变 |
| history anchor | 提供独立于 reverse state 的低频参照 |
| conditional scale | 区分高、低不确定区域 |
| diffusion time | 允许 correction 随反向阶段变化 |

前六项各有 C 个通道，time map 有 1 个通道，所以输入通道数为：

~~~math
6C+1.
~~~

tanh(epsilon/4) 和 tanh(log scale) 用于限制异常 state 产生的极端特征。

### 4.8 Adapter 网络

~~~text
Conv1d(6C+1 -> 64, kernel=5, padding=2)
SiLU
Conv1d(64 -> 64, kernel=3, dilation=2, padding=2)
SiLU
Conv1d(64 -> 64, kernel=3, dilation=4, padding=4)
SiLU
Conv1d(64 -> C, kernel=3, padding=1)
~~~

不同 dilation 提供多尺度时间感受野，使 adapter 能同时识别局部尖峰、短期振荡和较宽趋势偏移。

输出：

~~~math
\hat r_t=r_{max}\tanh(A_\eta(F_t)),
~~~

~~~math
\Delta\hat Y_{0,t}=\hat r_t\odot\sqrt g.
~~~

最后一层零初始化，因此未训练 adapter 的 correction 严格为零。

### 4.9 Loss

Response loss：

~~~math
L_{response,t}=
SmoothL1(\hat r_t,r_t^*;\beta=0.1).
~~~

Smooth L1 在小误差区域保持二次惩罚，对少数极端 rollout states 又比 MSE 更稳健。

为避免 adapter 在本来正确的 exact state 上做通用 forecast correction，再计算 identity branch：

~~~math
L_{identity,t}=
\|A_\eta(Y_t^{exact})\|_2^2.
~~~

它表达：

~~~text
状态在训练分布上   -> correction 接近 0
状态偏离训练分布   -> correction 对准 response gap
~~~

后期步骤权重：

~~~math
w_t=0.25+0.75\left(1-\frac{t}{S-1}\right).
~~~

越接近 t=0，clean response 对最终 forecast 越直接，因此权重更大。

总 loss：

~~~math
L_{NSR,t}=w_tL_{response,t}
+\lambda_{id}L_{identity,t}.
~~~

### 4.10 在线 unroll 训练

每个 batch 内完整展开两条链：

~~~text
初始化 exact_state 和 rollout_state

for t = S-1,...,1:
    1. 计算 exact/rollout clean response
    2. 构造 response target
    3. 更新一次 adapter
    4. 用更新后的 adapter 修正 rollout x0
    5. exact/rollout 使用同一噪声进入 t-1

在 t=0 再训练一次最终 response correction
~~~

修正后的 rollout state 会成为下一步 adapter 的输入。因此 adapter 训练时看到的是由当前版本自己产生的闭环状态分布，而不是固定的 baseline trajectory。

### 4.11 推理强度和 active steps

推理使用：

~~~math
\hat Y_{0,t}^{used}=
\hat Y_{0,t}^{raw}+
\lambda_{NSR}\Delta\hat Y_{0,t}.
~~~

网络参数决定 correction 的方向和条件变化，lambda_NSR 决定全局采用强度。两者分开后，可以不重训 adapter 就调整 correction strength。

active_steps 可以让 NSR 只在某些反向阶段工作，用于区分：

- early state drift；
- middle-chain error accumulation；
- late clean-response bias。

当 lambda_NSR=0 时，采样器严格退化为相同 PRIDGE 起点下的 baseline。

### 4.12 Center-only 模式

对一个 case 的 K 条 trajectory，普通 NSR 会产生 K 个 correction。Center-only 模式先计算：

~~~math
\bar\Delta_t=\frac1K\sum_{k=1}^{K}\Delta_t^{(k)}.
~~~

再使用：

~~~math
\Delta_t^{(k),used}=
\bar\Delta_t+\rho
(\Delta_t^{(k)}-\bar\Delta_t).
~~~

- rho=0：所有 members 使用相同 shift，只移动 ensemble center；
- rho=1：保留每条 trajectory 的完整 correction；
- 0<rho<1：在共享 center correction 与个体 correction 之间插值。

这用于避免强 correction 同时消除有用的 ensemble dispersion。

### 4.13 输出端 center/residual 解耦

另一种可选策略是在采样完成后拆分：

~~~math
m_b=mean_k(Y_b^{(k)}),
\qquad
m_c=mean_k(Y_c^{(k)}).
~~~

使用 NSR center shift：

~~~math
m=m_b+w_c(m_c-m_b),
~~~

但恢复 baseline centered residual：

~~~math
Y_{hybrid}^{(k)}=
m+(Y_b^{(k)}-m_b).
~~~

需要区分：

~~~text
NSR core
    在 reverse chain 内修正 clean response

Ensemble reconstruction policy
    在输出端决定保留多少 center shift 和 residual dispersion
~~~

后者是概率输出组合策略，不属于 ExposureResponseAdapter 网络本体。

## 5. PRIDGE 与 NSR 的协同设计

### 5.1 为什么不是重复模块

PRIDGE 只在入口执行：

~~~math
Y_{prior}\rightarrow Y_T^{bridge}.
~~~

NSR 在链内执行：

~~~math
\hat Y_{0,t}^{raw}
\rightarrow\hat Y_{0,t}^{corrected},
\qquad t=S-1,\ldots,0.
~~~

即使 PRIDGE 完全匹配初始终端分布，后续 learned posterior 仍可能使 rollout state 再次偏离 exact state。反过来，如果不修正起点，NSR 从第一步就要同时承担 terminal mismatch 和 internal exposure bias，学习目标会更复杂。

理想分工：

~~~text
PRIDGE：把反向链送到正确入口附近
NSR：反向运行过程中持续校正 denoiser response
~~~

### 5.2 训练顺序

~~~text
阶段 1：训练 NsDiff 主体
        f_phi、g_psi、denoiser

阶段 2：训练 PRIDGE
        目标是 terminal distribution matching

阶段 3：冻结主体与 PRIDGE
        训练 NSR ExposureResponseAdapter
        目标是 internal reverse response alignment
~~~

如果 PRIDGE 权重发生变化，NSR 应在最终 PRIDGE 固定后训练，因为 PRIDGE 会改变 NSR 推理时看到的初始状态分布。

### 5.3 联合推理伪代码

~~~python
f = mean_model(history, time_features)
g = variance_model(history).clamp_min(eps)

# PRIDGE: once
z_terminal = randn_like(f)
y_prior = f + sqrt(g) * z_terminal
y_state = pridge(y_prior, f, g)

previous_x0 = None

# NSR: every reverse step
for t in reversed(range(1, diffusion_steps)):
    eps_pred, sigma_pred = denoiser(
        history, history_mark, y_state, f, g, t
    )
    x0_raw = recover_clean_state(
        y_state, eps_pred, f, g, t
    )

    delta = nsr_adapter(
        history=history,
        state=y_state,
        x0_raw=x0_raw,
        eps_raw=eps_pred,
        previous_x0=previous_x0,
        prior=f,
        gx=g,
        t=t,
    )
    x0_used = x0_raw + nsr_strength * delta

    posterior_mean = (
        gamma0[t] * x0_used
        + gamma1[t] * y_state
        + gamma2[t] * f
    )
    y_state = posterior_mean + sqrt(sigma_pred) * randn()
    previous_x0 = x0_used.detach()

# t=0 clean readout and final NSR correction
y0 = final_clean_response(y_state)
y0 = y0 + nsr_strength * final_nsr_delta(...)
~~~

### 5.4 共同稳定性原则

两个模块都采用：

1. Residual form：只修正 baseline；
2. Zero initialization：未训练时保持 baseline；
3. Scale normalization：以 sqrt(g) 表示标准化 correction；
4. Bounded output：使用 tanh 限制异常修正；
5. Frozen-base option：保持辅助模块目标可解释；
6. Temporal convolution：沿 horizon 学习结构。

监督对象不同：

| 模块 | 监督对象 | Target |
|---|---|---|
| PRIDGE | terminal state sample set | forward terminal distribution |
| NSR | denoiser clean response | exact/rollout response gap |

## 6. 模块边界总结

PRIDGE 核心包含：

~~~text
PriorTerminalBridge 网络
+ terminal/distributional bridge loss
+ reverse-chain terminal-start replacement
~~~

NSR 核心包含：

~~~text
ExposureResponseAdapter
+ exact/rollout paired-chain training
+ per-step clean-response correction sampler
~~~

以下机制可以与 NSR 组合，但不是 NSR adapter 本体：

~~~text
输出端 center/residual 重组
conditional residual gate
额外 context center transport
周期性输出校正
~~~

从设计角度，PRIDGE 解决“从哪里开始反向扩散”，NSR 解决“反向扩散过程中 denoiser 如何响应偏离训练流形的状态”。两者分别对应 terminal alignment 与 internal exposure-response alignment。
