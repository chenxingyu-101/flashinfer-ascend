# MegaCompressor

基于 CATLASS DSL 的单 MIX kernel 融合算子。一次 launch 完成 `x @ wkv^T` / `x @ wgate^T` 双投影、按 `cmp_ratio` 分组的 softmax 加权 pooling、RMSNorm，并把每个 segment 末尾的投影行原地写回分页 `state_cache`。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend950 系列 | √ |
| Atlas A3 系列产品 | × |
| Atlas A2 系列产品 | × |

## 环境要求

- CATLASS Python DSL `2.3.0`（发行包 `ascend-catlass==2.3.0`）。本算子只支持该版本：管线参数按 2.3.0 写法使用 `tla.pipes.*`，2.2.1 及更早版本不再兼容。

## 接口

```python
import torch
import torch_npu  # noqa: F401
import flashinfer

cmp_kv = flashinfer.mega_compressor(
    x, wkv, wgate, state_cache, cmp_ratio, norm_w,
    state_block_table=None, cu_seqlens=None, seqused=None,
    start_pos=None, num_cores=None, eps=1e-20,
)
```

仅支持 packed TH（`x` 为 2-D `[T, 5120]`，`cu_seqlens` 必传）；3-D `[B, S, 5120]`（BSH）输入报 `ValueError`。

packed TH 示例（B = 1，`T` 个 token）：

```python
cmp_kv = flashinfer.mega_compressor(
    x, wkv, wgate, state_cache, 2, norm_w,
    state_block_table=torch.zeros((1,), dtype=torch.int32, device="npu"),
    cu_seqlens=torch.tensor([0, T], dtype=torch.int32, device="npu"),
    seqused=torch.full((1,), T, dtype=torch.int32, device="npu"),
    start_pos=torch.zeros((1,), dtype=torch.int32, device="npu"),
)
```

## 形状与约束

- 固定维度：

  - `HIDDEN = 5120`
  - `D = 512`（kv / score 各 512 列，cache 行宽 `ROW = 1024`）

- `x`：`[T, 5120]`（packed TH，仅此一种布局；`cu_seqlens` 必传）
- `cmp_ratio ∈ [2, 128]`
- `T` / 输出行数 `G ∈ [1, 65536]`（V4.1：输出 token 对齐，行数即 `T`），`BLK ∈ [1, 65536]`，`SLC ∈ [1, 4096]`
- 仅支持 ND 物理布局
- `state_cache` 按 `state_block_table[b]` 指定的 block、`pos % SLC` 原地更新，属调用的副作用，不是返回值

## 功能说明

伪代码如下：

```text
mega_compressor(x, wkv, wgate, state_cache, cmp_ratio, norm_w,
                state_block_table, cu_seqlens, seqused, start_pos, num_cores, eps):
    kv    = x @ wkv^T
    score = x @ wgate^T

    out = zeros([T, 512])                           # V4.1: token 对齐
    for 每个 segment b 的每个完整 cmp_ratio 分组 g:
        if 分组头位于 segment 起点之前:      # ratio 不整除 start_pos 时
            分组头的 kv / score 从 state_cache 读取
        pooled = sum(softmax(score) * kv)
        out[cu_seqlens[b] + (g + 1) * cmp_ratio - start_pos[b] % cmp_ratio - 1] = rmsnorm(pooled, norm_w, eps)

    # 每个 segment 末尾 SLC 行 projection 原地写回 ring cache
    state_cache[blk, pos % SLC] = [kv | score]

    return out
```

- 输出 token 对齐（V4.1）：第 `g` 个完整分组写在它最后一个 token 所在行 `lo + (g + 1) * cmp_ratio - start_pos[b] % cmp_ratio - 1`（`lo = cu_seqlens[b]`），其余行（段内空洞、`seqused` 之后、`cu_seqlens[-1]` 之后）严格为 0，每次调用都显式写 0
- 输出已完成 RMSNorm，调用方不得再做 RMSNorm
- `seqused` 限制每个 segment 的有效 token 数；`start_pos` 给出 ring 位置，`start_pos % cmp_ratio != 0` 时会读取上一 token 的历史行

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, 5120]` | BF16 | ND | packed TH 输入（仅支持此布局） |
| `wkv` | `[512, 5120]` | BF16 | ND | KV 投影权重 |
| `wgate` | `[512, 5120]` | BF16 | ND | score 投影权重 |
| `state_cache` | `[BLK, SLC, 1024]` | FP32 | ND | 分页 ring cache，kv 在列 `[0, 512)`、score 在列 `[512, 1024)` |
| `norm_w` | `[512]` | BF16 | ND | RMSNorm affine weight |
| `state_block_table` | `[B]` | INT32 | ND | 可选；缺省为单位映射 |
| `cu_seqlens` | `[B + 1]` | INT32 | ND | 必传，首项为 0、末项为 T |
| `seqused` | `[B]` | INT32 | ND | 可选；缺省为整段全有效 |
| `start_pos` | `[B]` | INT32 | ND | 可选；缺省为 0 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `cmp_kv` | `[T, 512]`（token 对齐） | BF16 | ND | pooling + RMSNorm 结果：完整分组写在它最后一个 token 所在行，其余行每次调用显式写 0；已归一化，调用方不得再做 RMSNorm |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `cmp_ratio` | int | - | `2 ≤ cmp_ratio ≤ 128` |
| `num_cores` | int? | `None` | 调度提示，不影响结果；缺省用当前设备的 cube 核数 |
| `eps` | float | `1e-20` | RMSNorm 的 eps，非负浮点；缺省即参考实现的 `1e-20`。运行时标量，不触发重编译 |

## 实现说明

- 单个 MIX kernel（`block_num = min(num_cores, cube 核数)`），cube 负责双投影 GEMM，AIV 负责 pooling / RMSNorm / cache 写回
- 核数不足时按 `KG = NB // (4 · MT)` 把每个 N tile 切成 KG 个 K 片，一片一 block；fp32 partial 写 GM，`kg == 0` 的 owner 在 UB 内按片求和，不使用 atomic
- 向量段由全部 `2 · NB` 个 AIV 共同承担（token 行、分组、pchg 按份额划分），RMSNorm 按 segment 批处理
- V4.1：输出 token 对齐后，所有非完成行由各 AIV 按输出行份额（`[G·a/A, G·(a+1)/A)`）在 norm 写入之后统一写 0，连续空洞合并成一次 MTE3；完成行与零行的谓词天然互斥，不加全图 barrier。`eps` 作为 `Float32` 运行时标量随 launch payload 传递，不进 metadata key / 编译 key
- `KG == 1` 与 segment-parallel 路径的 GEMM / pooling / cache 写回结构不变（V4.1 只改输出几何与 eps 传参）
- Host 侧对象复用：launch plan 按 metadata key 缓存（`_META_CACHE`，上限 64）、metadata / block-table 的 device 上传每个 plan 一次、workspace 按 device 复用并按需增长、编译结果按编译 key 缓存、payload launcher 按（编译 key, metadata key）缓存（`_LAUNCHERS`，上限 128，FIFO 淘汰）、绑定的 host 张量与 gamma fp32 均缓存；稳态每次调用只重建 desc 与标量并 patch payload，不重复分配
- 一致性与确定性：不使用 atomic，fp32 partial 按固定 K 片顺序归约；同一输入重复调用输出逐位一致，结果与 `num_cores` 无关。已知例外是 `cmp_ratio = 128` 且 `kg = 2` 的非共池路径上的跨瓦片残留行（PR#23 既有缺陷，客户场景 `cmp_ratio = 2` 不触发），该行内容不确定
