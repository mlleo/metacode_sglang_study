# Session 01 과제 — Soyeon-Son

## 0. 한 줄 요약

Qwen3-1.7B와 RTX 4090 환경에서 SGLang은 HF generate 대비 batch 1, 8, 32에서 각각 6.06배, 4.29배, 2.77배 높은 출력 토큰 처리량을 보였다.

## 1. 실험 환경

- Date: 2026-12-02
- GPU: NVIDIA GeForce RTX 4090
- GPU Memory: 24564 MiB
- Driver: 595.112.07
- SGLang: 0.5.23
- PyTorch: 2.14.1+cu130
- CUDA: 13.0
- Python: 3.12.3
- Model: Qwen/Qwen3-1.7B
- Platform: RunPod

상세 환경 정보: [env.txt](logs/env.txt)

서버 실행 명령:

```bash
python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --host 127.0.0.1 --port 30000 --log-level info
```

## 2. 질문과 예측

※ 실험 전 예측을 별도로 기록하지 않았으므로 이론적 예측을 실험 후 정리하였다.

| 질문 | 이론적 예측 | 근거 |
|---|---|---|
| Batch 증가에 따른 throughput 변화 | 증가 | Weight 재사용 |
| Batch 1 decode step 하한 | 3.44 ms | Weight 크기 / 메모리 대역폭 |
| Batch 1 최대 throughput | 290.7 tok/s | Roofline model |
| Compute-bound 전환점 | Batch 165 | Linear layer 기준 |
| 입력 길이 증가에 따른 TTFT | 증가 | Prefill 연산량 증가 |

### Part A. KV Cache 계산

#### A-1. 모델별 KV Cache 및 Weight 크기

KV Cache/token 계산식:

KV Cache/token = 2 × Layers × KV heads × Head dimension × 2 bytes

앞의 2는 Key와 Value를 의미하며, 뒤의 2 bytes는 BF16 자료형의 크기를 의미한다.

- Qwen3-1.7B: 2 × 28 × 8 × 128 × 2 = 114,688 bytes
- Qwen3-8B: 2 × 36 × 8 × 128 × 2 = 147,456 bytes
- Qwen2.5-7B-Instruct: 2 × 28 × 4 × 128 × 2 = 57,344 bytes

| Model | Layers | Q heads | KV heads | Head dim | KV/token (BF16) | Weights (BF16) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 28 | 16 | 8 | 128 | 112 KiB | 3.20 GiB |
| Qwen3-8B | 36 | 32 | 8 | 128 | 144 KiB | 15.27 GiB |
| Qwen2.5-7B-Instruct | 28 | 28 | 4 | 128 | 56 KiB | 14.17 GiB |

Weight 크기 계산:

- Qwen3-1.7B: 1.72B × 2 bytes = 3.44 GB = 3.20 GiB
- Qwen3-8B: 8.2B × 2 bytes = 16.40 GB = 15.27 GiB
- Qwen2.5-7B-Instruct: 7.61B × 2 bytes = 15.22 GB = 14.17 GiB

모델 구조 참고 자료:

- [Qwen3-1.7B config](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json)
- [Qwen3-8B config](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)
- [Qwen2.5-7B-Instruct config](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json)

#### A-2. KV pool 및 최대 요청 수

RTX 4090의 메모리를 24 GiB로 가정하고 mem_fraction_static = 0.7을 적용하였다.

- Static memory = 24 × 0.7 = 16.8 GiB
- KV pool = Static memory − Weight memory
- KV/request = KV Cache/token × Context length
- 최대 요청 수 = floor(KV pool / KV/request)

Context length = 4096 tokens

| Model | KV pool (GiB) | KV/request (GiB) | 최대 요청 수 |
|---|---:|---:|---:|
| Qwen3-1.7B | 13.60 | 0.4375 | 31 |
| Qwen3-8B | 1.53 | 0.5625 | 2 |
| Qwen2.5-7B-Instruct | 2.63 | 0.21875 | 12 |

실제 GPU에서는 엔진 오버헤드 및 추가적인 메모리 사용량으로 인해 이론적 최대 요청 수와 차이가 발생할 수 있다.

#### A-3. 8B 모델의 메모리 제약

Qwen3-8B는 BF16 weight만으로 약 15.27 GiB를 사용한다. 따라서 KV Cache에 사용할 수 있는 메모리가 제한되어 긴 context와 높은 동시성을 지원하기 어렵다.

해결 방법:

1. INT8 또는 INT4 weight quantization을 적용하여 모델 weight의 메모리 사용량을 감소시킨다.
2. FP8 KV Cache를 적용하여 토큰당 KV Cache의 메모리 사용량을 감소시킨다.

#### A-4. GQA와 MHA 비교

Qwen3-8B가 GQA 대신 MHA를 사용한다면 KV heads가 8개에서 32개로 증가한다고 가정할 수 있다.

KV/token = 2 × 36 × 32 × 128 × 2

= 589,824 bytes

= 576 KiB

KV Cache 사용량은 기존 GQA 대비 4배 증가한다.

4096-token 요청당 KV Cache:

576 KiB × 4096 = 2.25 GiB

Weight 크기를 동일하게 가정하더라도 기존 1.53 GiB의 KV pool에서는 4096-token 요청을 수용할 수 없다.

따라서 GQA는 KV Cache의 메모리 사용량을 감소시켜 더 높은 동시성과 긴 context를 지원하는 데 유리하다.

실제 MHA 구조로 변경하면 K/V projection의 parameter 수도 증가할 수 있으므로 동일한 weight 크기를 사용한 계산은 단순화된 비교이다.

### Part B. Roofline 계산

계산 조건:

- GPU: RTX 4090
- BF16 peak performance: 165 TFLOPS
- Memory bandwidth: 1.0 TB/s
- Qwen3-1.7B parameters: 1.72B
- BF16 weight: 3.44 GB

#### B-1. Batch 1 decode step 이론 하한

Memory access time:

T_memory = 3.44 × 10^9 / 10^12

= 0.00344 s

= 3.44 ms

Compute time:

T_compute = 2 × 1.72 × 10^9 / (165 × 10^12)

= 0.02085 ms

Decode step time:

T_step = max(T_memory, T_compute)

= 3.44 ms

Maximum throughput:

1000 / 3.44 = 290.7 tokens/s

메모리 읽기 시간이 연산 시간보다 크므로 batch 1 decode는 memory-bound이다.

#### B-2. Compute-bound 전환점

Ridge point = Peak FLOPS / Memory bandwidth

= 165 × 10^12 / 10^12

= 165 FLOPs/byte

Linear layer의 Arithmetic Intensity는 weight 읽기만 고려할 경우 batch size B에 비례한다.

AI ≈ B

따라서 batch 165에서 memory-bound와 compute-bound의 경계에 도달한다.

이는 KV Cache 및 activation 등의 메모리 접근을 제외한 이론적 계산이다.

#### B-3. KV Cache 읽기 고려

Context length가 2048 tokens인 요청 하나의 KV Cache 크기는 다음과 같다.

114,688 × 2048 = 234,881,024 bytes

= 224 MiB

Total memory read = Weight read + Batch × KV/request

Arithmetic Intensity:

AI = 2 × Parameters × Batch / Total memory read

| Batch | Weight read (GB) | KV read (GB) | Total read (GB) | AI (FLOPs/byte) |
|---:|---:|---:|---:|---:|
| 8 | 3.44 | 1.88 | 5.32 | 5.17 |
| 32 | 3.44 | 7.52 | 10.96 | 10.05 |
| 128 | 3.44 | 30.06 | 33.50 | 13.14 |

Batch가 증가하더라도 요청별 KV Cache 읽기 비용이 증가하므로 memory-bound 상태가 지속될 수 있다.

Batch 128의 경우 RTX 4090의 메모리 용량을 초과하는 가상의 계산 조건이다. 또한 attention 연산량과 기타 오버헤드는 제외하였다.

## 3. 실험 설계

### Part C-1. HF generate와 SGLang 비교

고정 조건:

- GPU: RTX 4090
- Model: Qwen3-1.7B
- Input length: 512 tokens
- Output length: 64 tokens

변경 조건:

- Inference engine: HF generate, SGLang
- Batch size: 1, 8, 32

측정 조건:

- Repeat: 3
- 비교 지표: Output throughput, batch makespan
- 추가 지표: TTFT, ITL, peak memory

실행 명령:

```bash
python3 session01_fundamentals/code/manual_decode.py \
  --out-len 64 \
  --out results/s01_manual.csv

python3 session01_fundamentals/code/hf_generate_baseline.py \
  --batches 1,8,32 \
  --in-len 512 \
  --out-len 64 \
  --repeat 3 \
  --out results/s01_hf.csv

bash common/launch.sh s01_compare

python3 session01_fundamentals/code/sglang_same_workload.py \
  --batches 1,8,32 \
  --in-len 512 \
  --out-len 64 \
  --repeat 3 \
  --out results/s01_sglang.csv
```

### Part C-2. 입력 길이에 따른 TTFT 측정

고정 조건:

- GPU: RTX 4090
- Model: Qwen3-1.7B
- Output length: 8 tokens
- Concurrency: 1
- Number of requests: 3
- Cache flush 적용

변경 조건:

- Input length: 128, 512, 2048 tokens

측정 지표:

- HF prefill latency
- SGLang TTFT

실행 명령:

```bash
for L in 128 512 2048; do
  python3 common/loadgen.py \
    --num 3 \
    --concurrency 1 \
    --flush \
    --input-len "$L" \
    --output-len 8 \
    --tag "s01_$L" \
    --out results/s01_ttft_vs_inlen.csv
done
```

### Part C-3. 그래프 생성

```bash
python3 session01_fundamentals/code/prepare_plots.py \
  --manual results/s01_manual.csv \
  --hf-generate results/s01_hf.csv \
  --sglang results/s01_sglang.csv \
  --ttft results/s01_ttft_vs_inlen.csv \
  --out-dir results/s01_plots

python3 common/plot.py \
  results/s01_plots/s01_plot_batch.csv \
  --x batch \
  --y tokens_per_s,batch_makespan_s \
  --group scope \
  --logx \
  --out figures/s01_engines.png

python3 common/plot.py \
  results/s01_plots/s01_plot_input.csv \
  --x input_len \
  --y ms \
  --group scope \
  --logx \
  --out figures/s01_input_ttft.png
```

## 4. 결과

### 4-1. Manual decode

| Batch | Prefill (ms) | Decode p50 (ms) | Decode p90 (ms) | Decode throughput (tok/s) | Peak memory (GiB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 28.56 | 27.373 | 27.939 | 36.5 | 3.30 |
| 8 | 100.82 | 27.697 | 28.344 | 288.6 | 3.85 |
| 32 | 487.40 | 28.082 | 28.663 | 1134.6 | 5.78 |

Batch size가 증가하면서 전체 decode throughput은 증가하였다. 반면 decode step의 p50 latency는 약 27~28 ms로 비교적 일정하게 유지되었다.

원시 데이터: [s01_manual.csv](results/s01_manual.csv)

### 4-2. HF generate vs. SGLang

| Batch | HF throughput (tok/s) | SGLang throughput (tok/s) | Speedup | HF makespan (s) | SGLang makespan (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 36.0 | 218.2 | 6.06× | 1.779 | 0.293 |
| 8 | 272.4 | 1169.2 | 4.29× | 1.879 | 0.438 |
| 32 | 898.1 | 2485.9 | 2.77× | 2.280 | 0.824 |

Speedup = SGLang throughput / HF generate throughput

![HF generate vs SGLang](figures/s01_engines.png)

원시 데이터:

- [s01_hf.csv](results/s01_hf.csv)
- [s01_sglang.csv](results/s01_sglang.csv)
- [s01_plot_batch.csv](results/s01_plots/s01_plot_batch.csv)

### 4-3. SGLang latency

| Batch | TTFT p50 (ms) | ITL p50 (ms) |
|---:|---:|---:|
| 1 | 20.54 | 4.313 |
| 8 | 80.68 | 5.285 |
| 32 | 200.86 | 7.049 |

Batch size가 증가하면서 전체 throughput은 증가하였지만 개별 요청의 TTFT와 ITL도 증가하였다.

이는 높은 전체 처리량과 개별 요청의 latency 사이에 trade-off가 존재함을 보여준다.

### 4-4. 입력 길이에 따른 TTFT

| Input length | HF prefill (ms) | SGLang TTFT p50 (ms) |
|---:|---:|---:|
| 128 | 29.47 | 14.44 |
| 512 | 28.65 | 20.27 |
| 2048 | 53.40 | 56.07 |

![Input length vs TTFT](figures/s01_input_ttft.png)

원시 데이터:

- [s01_ttft_vs_inlen.csv](results/s01_ttft_vs_inlen.csv)
- [s01_plot_input.csv](results/s01_plots/s01_plot_input.csv)

### 4-5. SGLang 서버 로그

서버 로그에서 확인한 주요 정보:

- Model weight memory: 약 3.28 GB
- KV Cache capacity: 121149 tokens
- K Cache memory: 약 6.47 GB
- V Cache memory: 약 6.47 GB
- KV Cache dtype: BF16

관련 로그:

- [server_baseline.log](logs/server_baseline.log)
- [server_s01_compare.log](logs/server_s01_compare.log)
- [s01_compare_log_summary.txt](results/s01_compare_log_summary.txt)

## 5. 해석

### Part D-1. I expected / I changed / I measured / I found

- **I expected:** SGLang이 HF generate보다 높은 출력 토큰 처리량을 보일 것으로 예상하였다.
- **I changed:** GPU, 모델, 입력 및 출력 길이를 고정하고 inference engine과 batch size를 변경하여 비교하였다.
- **I measured:** Output throughput, batch makespan, TTFT 및 ITL을 측정하였다.
- **I found:** SGLang은 batch 1, 8, 32에서 각각 6.06배, 4.29배, 2.77배 높은 처리량을 보였다. Batch 증가에 따라 전체 throughput은 증가하였으나 상대적인 성능 향상 폭은 감소하였다.

### Part D-2. 성능 차이 발생 원인

SGLang과 HF generate의 성능 차이를 설명하기 위해 세 가지 가설을 설정하였다.

1. CUDA Graph를 활용한 kernel launch 및 CPU 실행 오버헤드 감소
2. Continuous batching을 활용한 GPU 자원 이용 효율 증가
3. 최적화된 attention kernel 및 KV Cache 관리를 통한 메모리 접근 효율 향상

이 중 CUDA Graph 및 실행 오버헤드 감소 가설을 우선적으로 선택하였다.

Batch 1에서 가장 큰 성능 향상 배율인 6.06배가 관찰되었으며, batch 32에서는 상대적인 성능 향상 배율이 2.77배로 감소하였다.

SGLang의 batch 1 ITL은 4.313 ms로 이론적인 decode step 하한인 3.44 ms에 가까웠다. 반면 HF manual decode에서는 27.373 ms가 측정되었다.

이는 CUDA Graph 및 실행 오버헤드 감소 가설과 일치하지만, 해당 결과만으로 인과관계를 증명할 수는 없다.

또한 HF manual decode와 SGLang ITL은 측정 범위가 서로 다르므로 직접적으로 동일한 GPU 연산 시간으로 해석해서는 안 된다.

가설을 검증하기 위해서는 동일한 조건에서 CUDA Graph를 비활성화한 대조 실험을 수행하고 throughput 및 ITL의 변화를 비교할 필요가 있다.

관련 코드:

- `session01_fundamentals/code/manual_decode.py`
- `session01_fundamentals/code/hf_generate_baseline.py`
- `session01_fundamentals/code/sglang_same_workload.py`
- `common/launch.sh`

### Part D-3. 입력 길이에 따른 TTFT 변화

SGLang의 TTFT 중앙값은 입력 길이 128, 512, 2048 tokens에서 각각 14.44, 20.27, 56.07 ms로 증가하였다.

입력 길이가 128 tokens에서 2048 tokens로 16배 증가하였을 때 TTFT는 약 3.88배 증가하였다.

이는 입력 길이 증가에 따른 prefill 연산량 증가와 관련된 것으로 추정된다.

HF prefill은 각각 29.47, 28.65, 53.40 ms로 측정되었다. 128 tokens와 512 tokens 사이에서 소폭 감소하였으나 제한된 반복 횟수로 인해 일반화하기 어렵다.

특히 SGLang의 128 tokens 조건에서는 다음과 같은 측정 편차가 관찰되었다.

- Mean TTFT: 46.10 ms
- Median TTFT: 14.44 ms
- Maximum TTFT: 109.69 ms

초기 요청의 warm-up 또는 서버 실행 오버헤드 등이 영향을 주었을 가능성이 있지만 현재 데이터만으로 정확한 원인을 확인할 수는 없다.

HF는 prefill forward 시간을 측정하고 SGLang은 HTTP 통신과 서버 요청 처리 시간을 포함한 TTFT를 측정한다.

따라서 두 수치를 순수 GPU 연산 성능으로 직접 비교하기 어렵다.

후속 실험에서는 충분한 warm-up을 수행하고 각 조건의 반복 횟수를 10회 이상으로 증가시켜 측정값의 재현성을 확인하고자 한다.

## 6. 한계

- 단일 GPU 및 단일 모델을 사용하였기 때문에 다른 하드웨어와 모델로 결과를 일반화하기 어렵다.
- 조건별 반복 횟수가 제한적이므로 측정값의 변동성을 충분히 평가하기 어렵다.
- HF와 SGLang의 측정 범위에 차이가 존재한다.
- CUDA Graph, continuous batching 및 최적화된 kernel 각각의 성능 개선 효과를 독립적으로 분리하지 못하였다.
- Roofline 계산은 KV Cache 및 기타 메모리 접근을 단순화한 이론적 근사치이다.
- 이론적 예측은 실험 후 정리하였으므로 실제 사전 예측 기록과 구분해야 한다.
- Warm-up 및 sampling의 세부 설정은 추가 확인이 필요하다.

후속 실험에서는 충분한 warm-up을 수행하고 반복 횟수를 증가시키며, CUDA Graph 활성화 여부에 따른 대조 실험을 진행하고자 한다.

## 7. GPU 사용 기록

| 날짜 | GPU | 시작 | 종료 | 단가 ($/h) | 비용 ($) | 한 일 |
|---|---|---|---|---:|---:|---|
| 2026-12-02 | RTX 4090 | 확인 예정 | 확인 예정 | 0.35 (잠정) | 확인 예정 | 환경 설정, manual decode, HF/SGLang 비교 및 TTFT 측정 |

- 과제 목표 예산: $0.90
- 잔액 기준 전체 사용 비용 추정: $0.59
- GPU 비용과 CPU 및 Storage 비용의 구분: Billing Explorer 확인 후 확정

상세 GPU 사용 기록: [gpu_usage_log.csv](gpu_usage_log.csv)