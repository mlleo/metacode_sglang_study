
# Session 01 과제 — mynozgg-boop

## 0. 한 줄 요약

> RTX 4090에서 Qwen3-1.7B 모델의 추론 성능을 비교한 결과, SGLang은 HF generate() 대비 Batch 1에서 약 6.06배, Batch 32에서 약 2.81배 높은 처리량을 보였다.

## 1. 실험 환경

```text
date: 2026-11-30T12:33:31+00:00
NVIDIA GeForce RTX 4090, 24564 MiB, 595.112.07
sglang 0.5.23
torch 2.14.1+cu130 cuda 13.0
model: Qwen/Qwen3-1.7B
```

환경 정보 원본: [env.txt](logs/env.txt)

서버 실행 명령:

```bash
python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --host 127.0.0.1 --port 30000 --log-level info
```

## 2. 질문과 예측

| 질문 | 실험 전 예측 | 근거 |
|---|---|---|
| HF Decode step 시간 | 17ms, 이론 하한의 약 5배 | Python 및 GPU 커널 실행 오버헤드 |
| Batch 1, 8, 32의 step 시간 | 1 / 1.2 / 1.6배 | 가중치를 여러 요청에서 재사용 |
| Batch 1, 8, 32의 처리량 | 1 / 6.7 / 20배 | GPU 병렬 처리 |
| KV Cache OFF | 약 5배 느려질 것으로 예상 | 이전 토큰의 반복 계산 |
| SGLang Batch 1 ITL | 약 5ms | CUDA Graph 및 GPU 커널 최적화 |

위 수치는 실험 전에 설정한 가설이며 실제 측정값이 아니다.

## 3. 실험 설계

### 고정한 조건

- GPU: RTX 4090 24GiB
- 모델: Qwen3-1.7B
- 데이터 타입: BF16
- C1 입력 길이: 512 tokens
- C1 출력 길이: 64 tokens
- C1 반복 횟수: 3회

### 변경한 조건

- C1: 추론 엔진(HF generate(), SGLang) 및 Batch 크기(1, 8, 32)
- C2: 입력 토큰 길이(128, 512, 2048)
- C2 고정 조건: concurrency 1, 출력 8 tokens, 요청 3회, cache flush

C2 실험의 cache hit rate는 모두 0이었다.

### Warm-up 및 세부 실행 설정

- HF: 입력 32토큰, 출력 8토큰, Batch 1로 warm-up 1회 수행하였다. Greedy 방식(do_sample=False)과 KV Cache(use_cache=True)를 사용하고 min_new_tokens와 max_new_tokens를 동일하게 설정하였다.
- SGLang: 입력 32토큰, 출력 8토큰의 요청 2개를 동시에 보내 warm-up을 수행하였다. 매 반복 전에 Prefix Cache를 초기화하고 모든 요청이 지정한 출력 길이로 완료되었는지 검사하였다.
- 두 엔진 모두 Batch별 3회 반복 측정한 makespan의 중앙값을 사용하였다.
- SGLang의 세부 sampling 설정은 공통 요청 생성 및 클라이언트 코드에 따르며 별도로 변경하지 않았다.
- 두 엔진의 warm-up 방식과 입력 생성 방식에는 차이가 있으므로 완전히 동일한 실행 환경이라고 단정할 수 없다.

### 실행 명령

#### 실습 및 환경 구축

```bash
bash common/setup_pod.sh

python3 session01_fundamentals/code/manual_decode.py \
  --out-len 64 --out results/s01_manual.csv

bash common/launch.sh baseline

python3 common/kvcalc.py Qwen/Qwen3-1.7B --params-b 1.72

python3 session01_fundamentals/code/first_requests.py

bash common/stop.sh
```

#### C1. HF와 SGLang 비교

```bash
python3 session01_fundamentals/code/hf_generate_baseline.py \
  --batches 1,8,32 --in-len 512 --out-len 64 --repeat 3 \
  --out results/s01_hf.csv

bash common/launch.sh s01_compare

python3 session01_fundamentals/code/sglang_same_workload.py \
  --batches 1,8,32 --in-len 512 --out-len 64 --repeat 3 \
  --out results/s01_sglang.csv
```

#### C2. 입력 길이별 TTFT 측정

```bash
for n in 128 512 2048; do
  python3 common/loadgen.py --num 3 --concurrency 1 --flush \
    --input-len "$n" --output-len 8 \
    --tag "s01_${n}" --out results/s01_ttft_vs_inlen.csv
done

python3 common/logparse.py logs/server_s01_compare.log \
  > results/s01_compare_log_summary.txt

bash common/stop.sh
```

#### C3. 로컬 그래프 생성

Windows Git Bash에서 실행하였다.

```bash
DEST="submissions/session01/mynozgg-boop"

source .venv/Scripts/activate

python session01_fundamentals/code/prepare_plots.py \
  --manual "$DEST/results/s01_manual.csv" \
  --hf-generate "$DEST/results/s01_hf.csv" \
  --sglang "$DEST/results/s01_sglang.csv" \
  --ttft "$DEST/results/s01_ttft_vs_inlen.csv" \
  --out-dir "$DEST/results/s01_plots"

python common/plot.py "$DEST/results/s01_plots/s01_plot_batch.csv" \
  --x batch --y tokens_per_s,batch_makespan_s --group scope --logx \
  --out "$DEST/figures/s01_engines.png"

python common/plot.py "$DEST/results/s01_plots/s01_plot_input.csv" \
  --x input_len --y ms --group scope --logx \
  --out "$DEST/figures/s01_input_ttft.png"
```

## 4. 결과

### Part A. KV Cache 손계산

#### 모델 구조 비교

| 모델 | Layers | Q heads | KV heads | Head dim | KV/token (BF16) | Weights (BF16) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 28 | 16 | 8 | 128 | 112 KiB | 3.20 GiB |
| Qwen3-8B | 36 | 32 | 8 | 128 | 144 KiB | 15.27 GiB |
| Qwen2.5-7B-Instruct | 28 | 28 | 4 | 128 | 56 KiB | 14.17 GiB |

참고 자료:

- [Qwen3-1.7B config](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json)
- [Qwen3-8B config](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)
- [Qwen2.5-7B-Instruct config](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json)
- [Qwen3-8B 모델 카드](https://huggingface.co/Qwen/Qwen3-8B)
- [Qwen2.5-7B-Instruct 모델 카드](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

Qwen2.5-7B의 head dimension:

```text
hidden_size / num_attention_heads
= 3584 / 28
= 128
```

#### KV Cache 계산 과정

공식:

```text
KV bytes/token
= 2(K와 V) × layers × KV heads × head_dim × dtype bytes
```

BF16은 값 하나당 2 Bytes이다.

```text
Qwen3-1.7B:
2 × 28 × 8 × 128 × 2
= 114,688 Bytes = 112 KiB/token

Qwen3-8B:
2 × 36 × 8 × 128 × 2
= 147,456 Bytes = 144 KiB/token

Qwen2.5-7B:
2 × 28 × 4 × 128 × 2
= 57,344 Bytes = 56 KiB/token
```

#### 모델 가중치 계산 과정

```text
Weights = 전체 파라미터 수 × 2 Bytes

Qwen3-1.7B:
1.72 × 10^9 × 2 = 3.44 GB
= 약 3.20 GiB

Qwen3-8B:
8.2 × 10^9 × 2 = 16.40 GB
= 약 15.27 GiB

Qwen2.5-7B:
7.61 × 10^9 × 2 = 15.22 GB
= 약 14.17 GiB
```

1 GB는 10^9 Bytes이고, 1 GiB는 2^30 Bytes이다.

#### A-1. KV Pool 용량과 최대 요청 수

```text
GPU 메모리 예산 = 24 × 0.7 = 16.8 GiB

KV Pool = 16.8 GiB - Weights

요청당 KV 크기 = KV/token × 4096

최대 요청 수 = floor(KV Pool / 요청당 KV 크기)
```

| 모델 | KV Pool | 4096토큰 요청당 KV | 최대 요청 수 |
|---|---:|---:|---:|
| Qwen3-1.7B | 13.60 GiB | 0.4375 GiB | 31 |
| Qwen3-8B | 1.53 GiB | 0.5625 GiB | 2 |
| Qwen2.5-7B | 2.63 GiB | 0.21875 GiB | 12 |

계산 과정:

```text
Qwen3-1.7B:
floor(13.60 / 0.4375) = 31

Qwen3-8B:
floor(1.53 / 0.5625) = 2

Qwen2.5-7B:
floor(2.63 / 0.21875) = 12
```

모델 가중치가 클수록 KV Cache에 사용할 수 있는 공간이 줄어든다. 위 요청 수는 기타 GPU 메모리 사용량을 제외한 이론적인 상한이며 실제 동시 처리 가능 요청 수와 다를 수 있다.

#### A-2. 8B 모델의 BF16 메모리 문제

Qwen3-8B의 가중치는 약 15.27 GiB이므로 16.8 GiB의 정적 메모리 예산에서 KV Pool은 약 1.53 GiB만 남는다. 따라서 긴 문맥이나 많은 요청을 동시에 처리하기 어렵다.

해결 방법으로는 INT8 또는 INT4 양자화를 사용하여 가중치 크기를 줄이는 방법과 mem_fraction_static을 높이는 방법이 있다. 단, mem_fraction_static을 높이면 다른 연산에 필요한 여유 메모리가 부족해질 수 있으므로 주의해야 한다.

#### A-3. Qwen3-8B가 MHA 구조라면

MHA에서는 KV heads가 8개에서 32개로 증가한다.

```text
2 × 36 × 32 × 128 × 2
= 589,824 Bytes
= 576 KiB/token

4096토큰 요청당 KV:
576 × 4096 / 1024^2
= 2.25 GiB

최대 요청 수:
floor(1.53 / 2.25) = 0
```

KV Cache 크기가 4배 증가하여 같은 메모리 예산에서는 4096토큰 요청을 하나도 완전히 담을 수 없다. 이 계산은 기존 가중치 크기를 유지한다는 단순 가정이며 실제 MHA 구조에서는 파라미터 수도 달라질 수 있다.

#### 실제 서버의 KV Cache 확인

| 항목 | 값 |
|---|---:|
| 이론 KV/token | 112 KiB |
| kvcalc.py 최대 토큰 추정 | 127,291 |
| 실제 서버 최대 토큰 | 121,149 |
| 모델 로딩 메모리 | 3.28 GiB |
| K Cache | 6.47 GiB |
| V Cache | 6.47 GiB |

이론값과 실제 할당량은 메모리 예산의 단순화 및 서버의 추가 메모리 사용 등으로 차이가 발생할 수 있다.

### Part B. Roofline 손계산

가정:

- BF16 연산 성능: 165 TFLOPS
- 메모리 대역폭: 1.0 TB/s
- Qwen3-1.7B 가중치: 3.44 GB

#### B-1. Batch 1 Decode 이론 하한

```text
메모리 읽기 시간
= Weight bytes / Memory bandwidth

= 3.44 × 10^9 / (1.0 × 10^12)
= 0.00344초
= 3.44ms

최대 token/s
= 1 / 0.00344
= 약 290.7 tokens/s
```

가중치 읽기만 고려하면 토큰 하나를 생성하는 데 최소 약 3.44ms가 걸리며 최대 처리량은 약 291 tokens/s이다.

실제 실행에서는 KV 읽기, 연산, 커널 실행 등의 추가 비용이 발생한다.

#### B-2. Compute-bound 전환점

```text
Ridge Point
= Peak FLOPS / Memory bandwidth

= 165 × 10^12 / (1.0 × 10^12)
= 165 FLOPs/Byte
```

Linear layer에서 AI(Arithmetic Intensity)가 Batch 크기와 비슷하다고 가정하면 Batch 165가 이론적인 경계점이다.

Batch가 165보다 작으면 Memory-bound, 165보다 크면 Compute-bound 영역에 해당한다는 단순 근사를 얻을 수 있다.

#### B-3. Context 2K에서 KV 읽기 비용

요청마다 2048토큰을 참고한다고 가정하였다.

```text
요청 하나의 KV bytes
= 114,688 × 2048
= 234,881,024 Bytes
= 224 MiB

전체 KV bytes
= 요청 하나의 KV bytes × Batch
```

| Batch | Weight bytes | KV bytes | KV 크기 |
|---:|---:|---:|---:|
| 8 | 3,440,000,000 | 1,879,048,192 | 1.75 GiB |
| 32 | 3,440,000,000 | 7,516,192,768 | 7 GiB |
| 128 | 3,440,000,000 | 30,064,771,072 | 28 GiB |

모델 가중치는 Batch 내부에서 재사용할 수 있지만 KV Cache는 각 요청의 문맥에 따라 읽어야 한다.

Batch 32에서는 KV 읽기량이 약 7.52 GB로 가중치 3.44 GB보다 많아진다. 따라서 Batch가 증가하더라도 전체 메모리 읽기 부담이 증가하여 AI ≈ Batch라는 근사가 현실에서는 정확하지 않을 수 있다.

Batch 128은 KV Cache만 28 GiB이므로 RTX 4090의 전체 메모리 용량을 초과하는 이론적 조건이다.

### Part C. 실제 측정 결과

#### Manual Decode 실험

| Batch | Decode step p50 (ms) | Decode tokens/s |
|---:|---:|---:|
| 1 | 29.088 | 34.9 |
| 8 | 28.415 | 278.9 |
| 32 | 28.537 | 1110.9 |

Batch를 증가시키면 Decode step 시간은 거의 일정하게 유지되면서 전체 처리량은 크게 증가하였다.

Batch 1의 실제 Decode step 시간은 29.088ms로 스크립트의 이론 하한 3.41ms 대비 약 8.53배였다. 실험 전 예상했던 17ms보다 느리게 측정되었다.

KV Cache OFF의 Decode step 시간은 28.594ms로 측정되었다. 예상했던 5배의 성능 저하는 관찰되지 않았다. 이 결과만으로 KV Cache가 효과 없다고 판단할 수 없으며 실제 코드의 cache 처리 방식과 실험 조건을 추가 확인할 필요가 있다.

사전 예측의 출력 길이는 128토큰이었으나 필수 Manual Decode 실험은 64토큰으로 실행하였으므로 조건에 차이가 있다.

#### C1. HF generate()와 SGLang 비교

| Batch | HF tokens/s | SGLang tokens/s | HF makespan(s) | SGLang makespan(s) | 처리량 배율 |
|---:|---:|---:|---:|---:|---:|
| 1 | 36.0 | 218.1 | 1.777 | 0.293 | 6.06 |
| 8 | 269.8 | 1164.0 | 1.898 | 0.440 | 4.31 |
| 32 | 886.7 | 2493.4 | 2.310 | 0.821 | 2.81 |

처리량 계산식:

```text
tokens_per_s
= Batch × Output length / Batch makespan(s)
```

![HF와 SGLang 성능 비교](figures/s01_engines.png)

그림 1. 입력 512토큰, 출력 64토큰 조건에서 Batch별 처리량과 Batch makespan을 비교하였다. HF는 모델 로딩과 입력 ID 생성을 제외한 generate() 실행 구간을 측정하였고, SGLang은 클라이언트 요청 제출부터 마지막 HTTP 응답까지 측정하였다.

Batch makespan은 전체 Batch가 완료될 때까지의 시간이며 개별 요청 E2E latency와 구분한다.

#### C2. 입력 길이에 따른 응답 시작 시간

| 입력 토큰 | HF manual prefill (ms) | SGLang TTFT p50 (ms) | SGLang ITL p50 (ms) |
|---:|---:|---:|---:|
| 128 | 29.91 | 14.84 | 4.28 |
| 512 | 28.95 | 19.63 | 4.33 |
| 2048 | 54.70 | 54.70 | 4.44 |

![입력 길이별 응답 시작 시간](figures/s01_input_ttft.png)

그림 2. HF manual의 prefill forward 시간과 SGLang 클라이언트 TTFT를 비교하였다. SGLang TTFT에는 요청 준비, 대기, HTTP 통신 및 detokenize 등이 포함되므로 순수 GPU prefill 성능 비교가 아니다.

SGLang의 TTFT는 입력 길이가 128에서 2048토큰으로 증가할 때 14.84ms에서 54.70ms로 약 3.69배 증가하였다.

반면 ITL은 4.28~4.44ms로 비교적 일정하게 유지되었다.

#### 추가 실습 결과

- SGLang 첫 요청 실험의 TTFT: 14.8ms
- ITL p50: 4.18ms
- ITL p99: 4.58ms
- 8개 요청 순차 처리: 4.66초
- 8개 요청 동시 처리: 0.84초
- 동시 처리 속도 향상: 약 5.6배

서버 로그에서 `#running-req: 8` 및 `cuda graph: True`를 확인하였다.

#### 원시 결과 및 근거 파일

- [Manual Decode CSV](results/s01_manual.csv)
- [HF generate CSV](results/s01_hf.csv)
- [SGLang CSV](results/s01_sglang.csv)
- [TTFT CSV](results/s01_ttft_vs_inlen.csv)
- [서버 로그 요약](results/s01_compare_log_summary.txt)
- [실험 환경](logs/env.txt)
- [Baseline 서버 로그](logs/server_baseline.log)
- [비교 실험 서버 로그](logs/server_s01_compare.log)
- [Batch 그래프 입력 CSV](results/s01_plots/s01_plot_batch.csv)
- [Input 그래프 입력 CSV](results/s01_plots/s01_plot_input.csv)

모든 실험 결과는 직접 RunPod의 RTX 4090에서 실행하여 측정한 값이다.

## 5. 해석 — Part D

### D-1. I expected / I changed / I measured / I found

- **I expected**: SGLang이 HF generate()보다 빠르고 Batch가 증가하면 두 엔진 모두 처리량이 증가할 것으로 예상하였다.
- **I changed**: GPU, 모델, 입력 및 출력 토큰 길이를 고정하고 추론 엔진과 Batch 크기를 변경하였다.
- **I measured**: HF generate() 실행 구간과 SGLang HTTP Batch 완료 구간을 비교한 결과 SGLang의 처리량이 Batch 1에서 6.06배, Batch 8에서 4.31배, Batch 32에서 2.81배 높았다.
- **I found**: 두 엔진 모두 Batch가 증가하면 처리량이 증가했지만 SGLang의 상대적인 성능 우위는 감소하였다.

### D-2. SGLang 성능 향상 원인 가설

1. CUDA Graph

   반복되는 GPU 작업 순서를 미리 기록하여 재실행함으로써 CPU에서 GPU로 명령을 전달하는 오버헤드를 줄였을 가능성이 있다.

2. 최적화된 GPU Kernel

   연산 및 메모리 접근을 효율적으로 수행하는 커널이 실행 시간을 줄였을 가능성이 있다.

3. Scheduling

   여러 요청의 실행을 효율적으로 관리하고 GPU의 활용도를 높였을 가능성이 있다. 다만 HF도 Batch 연산을 수행하므로 Scheduling의 효과만 별도로 확인한 것은 아니다.

가장 그럴듯하다고 생각한 가설은 CUDA Graph에 의한 실행 오버헤드 감소이다.

서버 로그에서 `cuda graph: True`를 확인하였고 Batch 1에서 가장 큰 상대적 성능 향상이 나타났다. 작은 Batch에서는 명령 전달 등의 고정 오버헤드가 상대적으로 크게 작용할 수 있다고 생각하였다.

다만 CUDA Graph를 비활성화한 대조 실험을 실행하지 않았기 때문에 이를 확정된 원인으로 판단할 수 없다.

남은 교란 요인은 두 엔진의 측정 범위 차이이다. HF는 generate() 구간을 측정하고 SGLang은 HTTP 통신을 포함한 전체 Batch 완료 구간을 측정하였다.

관련 실험 코드:

- session01_fundamentals/code/hf_generate_baseline.py
- session01_fundamentals/code/sglang_same_workload.py
- common/launch.sh

### D-3. 입력 길이에 따른 응답 시간 해석

입력 토큰이 길어지면 모델이 처음 처리해야 하는 정보의 양이 증가하기 때문에 TTFT가 늘어나는 경향을 확인하였다.

SGLang에서는 입력 128토큰 대비 2048토큰에서 TTFT가 약 3.69배 증가하였지만 ITL은 거의 일정하였다.

HF에서는 입력 512토큰의 prefill 시간이 128토큰보다 약간 짧게 측정되었다. 그러나 측정 지점이 세 개뿐이므로 이러한 작은 차이를 일반화하기 어렵다.

다음 실험에서는 동일한 입력 길이 및 warm-up 조건에서 반복 횟수를 늘리고 중앙값과 측정값의 변동성을 확인하고 싶다.

## 6. 한계

- 이번 결과는 RTX 4090과 Qwen3-1.7B 조합에 대한 결과이므로 다른 GPU와 모델에 그대로 적용할 수 없다.
- HF와 SGLang의 측정 범위가 완전히 동일하지 않다.
- CUDA Graph, GPU Kernel, Scheduling의 효과를 각각 분리하여 측정하지 않았다.
- 입력 길이 및 Batch의 측정 지점이 제한적이다.
- KV Cache OFF 실험에서 예상과 다른 결과가 나왔으므로 구현 및 실행 조건에 대한 추가 확인이 필요하다.
- SGLang 결과 CSV의 peak_mem_gib 값이 비어 있어 두 엔진의 peak GPU 메모리를 직접 비교하지 않았다.
- 첫 SGLang 비교 시 서버가 실행되지 않아 Connection refused 오류가 발생하였다. 서버를 정상 실행한 후 다시 측정하였으며 실패한 결과는 처리량 비교에서 제외하였다.
- 선택 실험인 입력 길이 4K 및 8K 측정은 수행하지 않았다.

## 7. GPU 사용 기록

| 날짜 | GPU | 시작(KST) | 종료(KST) | 단가($/h) | GPU 비용($) | 한 일 |
|---|---|---|---|---:|---:|---|
| 2026-11-30 | RTX 4090 | 약 21:22 | 약 21:55 | 0.89 | 0.488 | 환경 구축, 필수 실습, C1, C2 |

- Cloud: Secure Cloud
- 실제 GPU 청구 시간: 1975초 (32분 55초)
- 실제 GPU 청구 비용: $0.488
- 저장 공간 포함 표시 단가: 약 $0.90/h
- 목표 예산: $0.90
- GPU 비용 기준 목표 예산의 약 54.2% 사용
- 청구 시간과 GPU 비용은 RunPod Billing Explorer 및 다운로드한 Billing CSV에서 확인하였다.
- 정확한 시작 및 종료 시각은 확인되지 않아 당시 기록을 바탕으로 추정하였다.
- 실험 결과를 로컬에 백업한 후 Pod를 종료하였다.

상세 기록: [gpu_usage_log.csv](gpu_usage_log.csv)
