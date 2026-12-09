# 壁仞 SUPA 单卡压测

`gpu_burn_supa` 支持 FP32 SGEMM 和逐元素 FMA 两种负载。两者都在指定设备上持续计算，将输出轮流写入不同显存区域，并在设备侧逐元素验证。已在 Biren288MY-96GB、SDK `2.0.0.0-27571.lkg`、`arch_20` 上验证。

## 编译与运行

在仓库根目录用 Bash 执行。驱动或 SDK 安装在其他目录时，请对应修改路径。

```bash
export SUPA_SDK=/usr/local/birensupa/sdk/2.0.0.0-27571.lkg
export LD_LIBRARY_PATH="$SUPA_SDK/targets/x86_64-linux/lib:/usr/local/birensupa/driver/brumd/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
make supa
./gpu_burn_supa -l
./gpu_burn_supa -i 0 -m 256 --self-test 60
```

| 参数 | 含义 |
|---|---|
| `--mode gemm` | 默认负载，以 suBLAS SGEMM 对相同的 FP32 输入反复计算。计算库选择具体设备实现。 |
| `--mode fma --dtype fp16` | 可选 `fp16`、`fp32`、`fp64`。每线程处理最多 4 条独立计算链，每个元素执行 128 次指定精度的融合乘加。 |
| `-i N`、`-l` | 指定设备（默认 0）或列出可见设备。每个进程压一张卡。 |
| `-m 256`、`-m 5%` | 工作缓冲区预算，以 MiB 或当时空闲显存的百分比计，默认 256 MiB。实际分配向下取整到完整缓冲区，运行时和库另占显存。 |
| `--size N` | 默认 2048，范围 1 至 8192。GEMM 的矩阵为 N×N；FMA 处理 N² 个独立元素。 |
| `--self-test` | 计时前复制参考结果，注入一个 NaN，并要求比较 kernel 恰好检出一个异常。 |
| 末尾的秒数 | 默认 60。每次计算与比对完成后检查时间。 |

例如，在设备 0 分别进行三次 10 秒的算术压测：

```bash
for dtype in fp16 fp32 fp64; do
    ./gpu_burn_supa -i 0 --mode fma --dtype "$dtype" --self-test 10 || break
done
```

当前 SDK 的双精度压测使用 FMA。`--mode gemm -d` 会报错。监控温度、功耗、利用率和显存占用可在节点的另一终端执行 `watch -n 1 brsmi`。

## 结果与覆盖范围

程序首先在设备上生成一份参考输出，用 CPU 独立复算 4 个位置。随后轮流计算每个目标槽，将全部输出与参考结果逐元素精确比较，任何非有限值也计为错误。结束时再次抽查参考输出。FP32 SGEMM 的输入是可精确表示的小整数。该方法能发现重复计算不一致和抽查点的系统性错误；所有输出以相同方式出错且避开抽查点时，交叉比对可能通过。

GEMM 至少需要 4 个完整缓冲区（A、B、参考、目标），FMA 至少需要 2 个（参考、目标）。`targets_touched=x/y` 给出实际写入并验证的目标槽数。若 x 小于 y，可以增加运行时间。显存预算决定工作集大小，无法据此宣称通过整卡显存位模式测试。

`checked` 是已完成且逐元素校验通过的输出数。`effective_TFLOP/s` 使用计时区间内的总运算量除以墙钟时间，包含比较和错误计数回读；GEMM 以 2N³、FMA 以每元素 256 FLOP 计。这一数值适合观察持续压测期间的变化。独立计算 kernel 的峰值需按设备事件单独计时。

正常结束打印 `PASS` 并返回 0。校验、参数、分配或设备调用失败时，程序给出错误并返回 1。`Ctrl+C` 或 SIGTERM 使程序在当前计算和比对完成后退出，打印 `STOPPED` 并返回 130。
