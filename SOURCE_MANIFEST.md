# SCDIFF 核心源码清单

`src/` 和 `tools/` 整体快照用于保留原实验类的内部 import 依赖。任务核心文件如下。

## 主体网络

```text
src/models/NsDiff.py
src/layer/denoise.py
src/layer/mu_backbone.py
src/layer/g_backbone.py
src/layer/nsdiff_utils.py
src/experiments/prob_forecast.py
src/experiments/NsDiff.py
src/nn/tmdm_diffusion_utils.py
src/utils/sigma.py
```

## PRIDGE

```text
src/layer/terminal_adapter.py              PriorTerminalBridge
src/experiments/NsDiff.py                  distributional loss
src/layer/nsdiff_utils.py                  adapt_terminal_start
```

## NSR

```text
src/layer/exposure_response_alignment.py   adapter 与 sampler
tools/train_exposure_response_alignment.py paired-state 训练
tools/eval_pridge_nsr.py                    纯组合验证选择与一次测试
```

## 数据与设置

```text
data/ETTh1/ETTh1.csv
configs/nsdiff.yml
configs/etth1_pridge_nsr.json
torch_timeseries/
src/metrics/
```

`tools/` 中保留其他诊断脚本只是为了 import 完整性；默认脚本不会调用 PST、SSSC、context transport、output calibration 或 hybrid residual restoration。
