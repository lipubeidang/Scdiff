# SCDIFF：NsDiff + PRIDGE + NSR 独立实验包

SCDIFF 是从当前工作区抽出的可运行快照，包含 NsDiff 主体网络、PRIDGE、NSR、ETTh1 数据与实验设置，以及三个干净的运行入口。

## 目录

```text
SCDIFF/
├── configs/                       # NsDiff 和纯组合实验参数
├── data/ETTh1/ETTh1.csv           # ETTh1 数据
├── docs/PRIDGE_NSR_IMPLEMENTATION.md
├── scripts/
│   ├── train_pridge_etth1.ps1
│   ├── train_nsr_etth1.ps1
│   └── eval_pure_pridge_nsr_etth1.ps1
├── src/                           # 主体与模块源码快照
├── tools/                         # NSR 训练/评估依赖快照
├── torch_timeseries/              # Windows compatibility shim
├── SOURCE_MANIFEST.md
└── verify_scaffold.py
```

运行前必须进入本目录，因为实验代码使用相对路径读取数据、配置和结果：

```powershell
Set-Location D:\vsproject\TIMESERIES\NsDiff\SCDIFF
```

## 为什么 0.382811 有实验级污染风险

问题不是把测试未来值直接送进网络，而是同一个很小的 test block 被反复用于开发和诊断：

1. fast protocol 只有 8 个 validation windows 和 8 个 test windows；
2. 多个候选配置会逐个计算并保存 test diagnostic；
3. 方法结构和超参数经过多轮修改后，仍反复查看同一 test block；
4. `0.382811` 还包含 residual gate 和 validation-fitted context transport；
5. 表格 raw baseline 与其余方法没有全部使用同一个 paired evaluator。

这会形成 human-in-the-loop test adaptation。SCDIFF 默认的“纯 PRIDGE+NSR”只包含：

```text
distributional PRIDGE
+ reverse-chain NSR
```

默认入口不调用 PST、SSSC、conditional residual gate、context transport、周期输出校准、baseline residual restoration 或 oracle prior。NSR strength 只在 validation 上选择；选定后 test 只比较一次 PRIDGE baseline 和实际的 NSR 反向链输出。

## ETTh1 设置

| 参数 | 值 |
|---|---:|
| history/window | 168 |
| prediction length | 192 |
| channels | 7 |
| frequency | hourly |
| diffusion steps | 20 |
| ensemble samples | 100 |
| scaler | StandardScaler，train-only fit |

固定时间边界：

```text
train end = 12*30*24 = 8640
validation end = 8640 + 4*30*24 = 11520
test end = 11520 + 4*30*24 = 14400
```

Validation/test 会向前保留 history overlap，但 forecast target 不跨越各自边界。

## 1. 训练主体与 PRIDGE

正式完整切分：

```powershell
.\scripts\train_pridge_etth1.ps1
```

仅快速调试：

```powershell
.\scripts\train_pridge_etth1.ps1 -FastEval
```

默认训练种子为 `1, 1232132, 3`。结果写入 SCDIFF 自己的 `results/`。

## 2. 训练 NSR adapter

对一个明确 PRIDGE checkpoint 执行：

```powershell
.\scripts\train_nsr_etth1.ps1 `
  -CheckpointDir ".\results\runs\<model>\ETTh1\w168h1s192\<run-id>" `
  -Seed 1
```

默认使用 `train_start=exact`、`target_mode=response`，冻结主体与 PRIDGE，只训练 ExposureResponseAdapter。

正式实验默认遍历完整 validation/test；仅排查代码时才添加 `-FastEval`。测试链候选诊断默认关闭。

## 3. 评估纯 PRIDGE+NSR

```powershell
.\scripts\eval_pure_pridge_nsr_etth1.ps1 `
  -CheckpointDir ".\results\runs\<model>\ETTh1\w168h1s192\<run-id>" `
  -AdapterPath ".\results\nsr\seed1\exposure_response_adapter_seed1.pth" `
  -Seed 1
```

该入口比较 PRIDGE baseline 与纯 NSR 反向链结果，不调用 hybrid residual restoration、gate、context 或 PST。默认遍历完整 validation/test；只做快速冒烟测试时可添加 `-FastEval`。

## 验证抽离目录

```powershell
& C:\Users\fangyang\anaconda3\envs\fang_3_9\python.exe .\verify_scaffold.py
```
