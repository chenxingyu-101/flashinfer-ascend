# MegaCompressor

DeepSeekV4.1-flash模型专用MegaCompressor融合算子，基于 CATLASS DSL 开发。一次 launch 完成 `x @ w_kv^T` / `x @ w_gate^T` 双投影、按 `cmp_ratio` 分组的 softmax 加权 pooling、RMSNorm，并把每个 segment 末尾的投影行原地写回分页 `state_cache`。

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
import flashinfer

cmp_kv = flashinfer.mega_compressor(
    x, w_kv, w_gate, state_cache, cmp_ratio, norm_weight_cmpkv,
    state_block_table=None, cu_seqlens=None, seqused=None,
    start_pos=None, eps=1e-20,
)
```

## 形状与约束

- `cmp_ratio ∈ [2, 128]`
- `D = 512`（kv / score 各 512 列，cache 行宽 `ROW = 1024`）

## 功能说明

伪代码如下：

```python
mega_compressor(x, w_kv, w_gate, state_cache, cmp_ratio, norm_weight_cmpkv,
                state_block_table, cu_seqlens, seqused, start_pos, eps):
    kv    = x @ w_kv^T
    score = x @ w_gate^T

    out = zeros([T, 512])    
    for 每个 segment b 的每个完整 cmp_ratio 分组 g:
        if 分组头位于 segment 起点之前:      # ratio 不整除 start_pos 时
            分组头的 kv / score 从 state_cache 读取
        pooled = sum(softmax(score) * kv)
        out[cu_seqlens[b] + (g + 1) * cmp_ratio - start_pos[b] % cmp_ratio - 1] = rmsnorm(pooled, norm_weight_cmpkv, eps)

    # 每个 segment 末尾 SLC 行 projection 原地写回 ring cache
    state_cache[blk, pos % SLC] = [kv | score]

    return out
```

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, 5120]` | BF16 | ND | token block，`1 ≤ T ≤ 65536` |
| `w_kv` | `[512, 5120]` | BF16 | ND / FRACTAL_NZ | KV 投影权重；布局自动识别，见下 |
| `w_gate` | `[512, 5120]` | BF16 | ND / FRACTAL_NZ | score 投影权重；布局自动识别，见下 |
| `state_cache` | `[BLK, SLC, 1024]` | FP32 | ND | 分页 ring cache，kv 在列 `[0, 512)`、score 在列 `[512, 1024)` |
| `norm_weight_cmpkv` | `[512]` | BF16 | ND | RMSNorm affine weight |
| `state_block_table` | `[B]` | INT32 | ND | 可选；缺省为单位映射 |
| `cu_seqlens` | `[B + 1]` | INT32 | ND | 必传，首项为 0、末项为 T |
| `seqused` | `[B]` | INT32 | ND | 可选；缺省为整段全有效 |
| `start_pos` | `[B]` | INT32 | ND | 可选；缺省为 0 |

`w_kv` / `w_gate` 的布局不加参数，按张量自身的 npu format 自动识别：ND 是 `[512, 5120]` 行主序张量；FRACTAL_NZ 是带 NZ 格式的同一个 `[512, 5120]` 张量，或它的物理 `[320, 32, 16, 16]` view（`(k1, h1, h0, k0)`，`k0` 最快，同一块内存，只能由 2-D NZ `view` 得到）。两个权重必须同为 ND 或同为 NZ（混用报错）。NZ 权重原地读取，不会被转成 ND；精度与 ND 一致。NZ 是兼容性支持（方便已持有 NZ 权重的调用方直接传入），实测设备耗时与 ND 持平（±2%），不承诺收益。

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `cmp_kv` | `[T, 512]` | BF16 | ND | pooling + RMSNorm 结果：完整分组写在它最后一个 token 所在行，其余行每次调用显式写 0 |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `cmp_ratio` | int | - | `2 ≤ cmp_ratio ≤ 128` |
| `eps` | float | `1e-20` | RMSNorm 的 eps，非负浮点； |

