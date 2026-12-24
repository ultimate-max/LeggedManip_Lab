# B2-Z1 双负载 PINN

## 训练与恢复

在工程根目录、已安装 Isaac Lab 的 Python 环境中运行。以下命令从旧的 EE 模型开始，使用新的完整课程。

```bash
python scripts/rsl_rl/train_pinn.py --task B2-Z1-Flat-PINN --headless \
  --num_envs 1024 --run_name dual_payload \
  --resume --load_run 2026-12-24_09-38-59_full_relax --checkpoint model_9500.pt
```

从零开始时去掉最后一行及上一行末尾的续行符。WBC 仿真任务使用 B2-Z1-WBC-PINN。恢复双分支训练时显式指定对应的运行目录和检查点，沿用相同的课程。只用 --resume 会匹配最新运行，可能误选短测模型。

- 旧 EE 检查点恢复 PPO、迁移 EE 网络，将新增的输入列初始化为零。BASE、PINN 优化器和辨识课程重新开始。
- 双负载检查点保存两个分支、优化器、配置及课程。恢复后从下一轮开始，重新采集历史与回放样本。
- --no-curriculum 可直接联合训练两个负载，适用于短测。100 帧历史填满之后才有有效样本。
- 默认课程按 nominal、ee_only、base_light、base_dynamic、dual、dual_heavy、identification 推进。BASE 上限依次为 0、0、5、10、10、20、20 kg。EE 开启时为 0～2 kg。第一阶段只更新 PPO，最后阶段只更新 PINN。达到阶段最大轮数也会切换，需结合跟踪和跌倒指标检查策略适应情况。
- 变更负载范围时各环境在下一次自然 reset 生效，旧环境的历史不进入新阶段回放。负载配置相同的阶段可以连续更新。

## 模型与数据

配置位于 `source/LeggedManip_Lab/LeggedManip_Lab/pinn/config/pinn_cfg.py`。质量和长度均采用 SI 单位。BASE 是带随机安装位置和偏航的刚性长方体，EE 使用球、圆柱和长方体。只合并刚体参数，不增加可视网格和碰撞几何。20 kg 是仿真采样上限，使用前需按实际平台承载能力与安装空间调整。PINN 任务关闭了原有全连杆质量、惯量及 BASE 质心独立扰动以隔离辨识目标，普通任务不变。

- 88 维输入由原 73 维、EE 局部角速度和四足在 BASE 坐标系中的三轴接触力组成。实机需要对应力传感或估计，替换后需验证噪声与延迟。
- EE 使用最近 50 帧。BASE 在最近 100 帧每 4 帧取一次，包含最后一帧，并接收停止梯度的 EE 参数。两个分支都使用独立的质量质心头和惯量头。
- `DualPinn.predict_params(history)` 接收 [N,100,88]，输出 [N,20]。前 10 维是 BASE 附加负载，后 10 维是 EE 附加负载。顺序各为 [m, mcx, mcy, mcz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz]，惯量以各自连杆原点为参考。网络内部 inertia_com 和辨识误差以负载质心为参考。
- 两个分支分别监督单位质量惯量、旋转力矩和完整 wrench。联合损失用真实运动和负载标签构造 12×20 回归矩阵，保留基座 6 行和机械臂 6 行。腿部的直接负载项为零。该损失衡量附加广义力重建误差，不使用实测逆动力学残差。
- PPO Actor 保留 policy 观测。Critic 沿用原来的 EE privileged 标签。BASE 标签单独保存。当前工程没有把估计参数写回 OCS2 或 WBC 控制器。

## 判断惯量是否学到了形状

在 TensorBoard 检查 Validation/base 和 Validation/ee。原 Validation 下的单负载标签继续表示 EE。

| 指标 | 含义 |
|---|---|
| inertia_shape_r2 | 相对固定的真实质量各向同性基线的平方误差改善率，大于 0 表示优于基线 |
| probe_delta_error | 大小两组的平均单位质量惯量差值相对误差。0 表示完全匹配，1 是输出相同惯量时的水平 |
| inertia_global_nrmse、inertia_relative_median、inertia_relative_p90 | 同时观察总体误差、典型样本和长尾 |
| rotational_torque_rmse | 仅惯量偏差造成的旋转力矩 RMSE，单位 Nm |
| Identifiability/combined_rank | 理想回归矩阵的秩，上限 20。满秩不保证网络准确 |
| Identifiability/base_given_ee_lambda_min、ee_given_base_lambda_min | 消去另一负载参数后的条件信息量 |

默认保留 20% 环境用于 PINN 验证。其中至多一半、最多 64 个环境按 4 个一组构造形状对照，不进入 PINN 训练或常规验证。每组交叉组合两种 BASE 和两种 EE 尺寸，质量和中心固定，运动和接触状态仍可能不同。对照环境不足 4 个或未形成有效历史时不记录该指标。自定义安装范围或质量时请同步检查对照负载规格，可将 shape_probe_envs 设为 0 关闭。

## 测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=2 python -m pytest -q tests
```

测试覆盖惯量物理一致性、部分重置、双负载回归、Schur 补、参数迁移、分支梯度隔离和形状对照。短测检查数据通路，精度需要完整训练后在独立轨迹上验证。
