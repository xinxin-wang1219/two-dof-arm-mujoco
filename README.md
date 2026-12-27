# MuJoCo 2 自由度机械臂控制实验

本项目使用 MuJoCo 4.2 实现一个平面两连杆机械臂，完成关节信息读取、显式关节 PD
控制、数值逆运动学和笛卡尔直线轨迹跟踪。

## 1. 模型

- 连杆长度：`L1 = 0.40 m`，`L2 = 0.30 m`
- 关节：`shoulder_joint`、`elbow_joint`
- 关节类型：绕 z 轴转动的 revolute hinge
- 关节限位：`[-pi, pi] rad`
- 初始关节角：`q_initial = [0.0, 0.0] rad`
- 仿真步长：`0.001 s`
- 重力设为 0，便于单独验证控制、逆运动学和轨迹跟踪
- 该任务不涉及接触，因此关闭机械臂几何体碰撞，避免底座与连杆装饰几何误接触

正运动学为：

```text
x = L1 cos(q1) + L2 cos(q1 + q2)
y = L1 sin(q1) + L2 sin(q1 + q2)
```

解析雅可比矩阵为：

```text
J = [-L1 sin(q1) - L2 sin(q1+q2)   -L2 sin(q1+q2)]
    [ L1 cos(q1) + L2 cos(q1+q2)    L2 cos(q1+q2)]
```

## 2. 运行

激活已经安装好的环境：

```powershell
conda activate arm_sim
cd "C:\Users\24964\Documents\ChatGPT\git项目\two_dof_arm_mujoco"
python arm_task.py
```

运行自动测试：

```powershell
python -m unittest discover -s tests -v
```

## 3. 第一部分：打印模型信息

程序通过 MuJoCo 模型对象读取：

- `model.njnt`：关节数量
- `model.joint(i).name`：关节名称
- `model.jnt_range[i]`：关节限位
- `model.jnt_qposadr` 和 `model.jnt_dofadr`：关节状态地址

## 4. 第二部分：关节空间 PD 控制

显式控制器为：

```text
tau = Kp * (q_target - q) - Kd * q_dot
```

程序先计算力矩并限幅，再把力矩写入 MuJoCo 的 `data.ctrl`，每个控制周期调用一次
`mj_step`。控制参数为：

```text
Kp = [12, 6] N*m/rad
Kd = [2.4, 1.2] N*m*s/rad
torque_limit = [25, 15] N*m
```

目标为 `q_target = [0.5, -0.3] rad`。每个 1 ms 步进后计算关节误差的欧氏范数
`||q_target - q||`，当误差小于 `0.01 rad` 时停止；如果达到 5 秒仍未满足条件，
程序会标记超时并报错。

## 5. 第三部分：直线轨迹与数值逆运动学

轨迹从第二部分仿真结束时的实际末端位置开始，到
`p_target = [0.3, 0.2] m` 结束，使用 `numpy.linspace` 离散为 160 个点。

对每个路径点调用阻尼最小二乘逆运动学：

```text
e = p_target - p_current
dq = J^T (J J^T + lambda^2 I)^(-1) e
```

程序对 `dq` 做最大步长限制，并把候选关节角裁剪到关节限位内。成功条件为末端
位置误差不超过 `1e-6 m`。如果某个路径点求解失败，生成器打印 `[WARNING]`，
并保持上一可行关节角，不会把发散或越界的解送入控制器。

位置控制阶段不再直接跟踪末端笛卡尔误差，而是把每个逆解关节角作为位置指令，
使用关节空间 PD 位置伺服生成力矩：

```text
Kp = [160, 90] N*m/rad
Kd = [12, 6.5] N*m*s/rad
```

每个路径点最多等待 500 个仿真步，直到关节跟随误差不超过 `1e-4 rad` 且关节
速度范数不超过 `1e-3 rad/s`。

程序在每个仿真步记录实际末端坐标，并计算它到理想有限直线段的最短欧氏距离，
最终输出所有记录点中的最大偏差。

## 6. 输出文件

- `outputs/run_output.txt`：终端完整输出
- `outputs/ik_waypoints.csv`：160 个路径点、逆解关节角、IK 残差与迭代次数
- `outputs/actual_trajectory.csv`：每步实际关节角、末端坐标和直线偏差
- `outputs/trajectory.png`：理想直线与实际末端轨迹对比图

## 7. 代码结构

- `model/two_dof_arm.xml`：MuJoCo MJCF 模型
- `arm_task.py`：模型封装、PD 控制、数值 IK、位置伺服、偏差计算与主程序
- `tests/test_arm_task.py`：模型、FK、雅可比、PD、IK、不可达保持和几何距离测试

本项目是课程控制实验，没有训练强化学习模型，也没有对真实机械臂进行控制。
