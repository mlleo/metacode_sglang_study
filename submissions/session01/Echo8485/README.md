# Session 01 과제 — 숫자로 말하는 추론의 기초

- 제출자: 김지훈
- GitHub ID: Echo8485
- 실험 날짜: 2026-12-02

## 0. 한 줄 요약

RTX 4090에서 Qwen3-1.7B를 사용하여 HF generate()와
SGLang을 비교한 결과, SGLang은 Batch 1, 8, 32에서
각각 6.31배, 4.49배, 2.93배 높은 처리량을 기록하였다.

## 1. 실험 환경

```text
date: 2026-12-02T06:35:19+00:00
NVIDIA GeForce RTX 4090, 24564 MiB, 595.112.07
sglang 0.5.23
torch 2.14.1+cu130 cuda 13.0
model: Qwen/Qwen3-1.7B
runpod_pod_id: r75cnp51gerzaw
```

서버 실행 명령:

```text
# CMD: python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --host 127.0.0.1 --port 30000 --log-level info 
```

## 2. 질문과 예측


### Part A. KV Cache 손계산

#### A-1. 모델별 설정

| 모델 | Layers | Q Heads | KV Heads | Head Dim | KV/token | Weight |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 28 | 16 | 8 | 128 | 112 KiB | 3.204 GiB |
| Qwen3-8B | 36 | 32 | 8 | 128 | 144 KiB | 15.274 GiB |
| Qwen2.5-7B-Instruct | 28 | 28 | 4 | 128 | 56 KiB | 14.175 GiB |

#### 계산 공식

KV Cache/token = 2 × Layers × KV Heads × Head Dim × 2 Bytes

Weight(GiB) = 전체 파라미터 수 × 2 / 1024³

#### Qwen3-1.7B

- KV = 2 × 28 × 8 × 128 × 2
- KV = 114,688 Bytes = 112 KiB
- Weight = 1.72 × 10⁹ × 2 / 1024³
- Weight = 약 3.204 GiB

#### Qwen3-8B

- KV = 2 × 36 × 8 × 128 × 2
- KV = 147,456 Bytes = 144 KiB
- Weight = 8.2 × 10⁹ × 2 / 1024³
- Weight = 약 15.274 GiB

#### Qwen2.5-7B-Instruct

- Head Dim = 3584 / 28 = 128
- KV = 2 × 28 × 4 × 128 × 2
- KV = 57,344 Bytes = 56 KiB
- Weight = 7.61 × 10⁹ × 2 / 1024³
- Weight = 약 14.175 GiB

#### A-2. KV Pool 및 최대 요청 수

Static Memory = 24 × 0.7 = 16.8 GiB

KV Pool = Static Memory - Weight

최대 요청 수 = floor(KV Pool Bytes / (4096 × KV Bytes/token))

| 모델 | KV Pool | 요청당 KV | 최대 요청 수 |
|---|---:|---:|---:|
| Qwen3-1.7B | 13.596 GiB | 448 MiB | 31 |
| Qwen3-8B | 1.526 GiB | 576 MiB | 2 |
| Qwen2.5-7B-Instruct | 2.625 GiB | 224 MiB | 12 |

요청별 계산:

- Qwen3-1.7B: floor(13.596 × 1024 / 448) = 31
- Qwen3-8B: floor(1.526 × 1024 / 576) = 2
- Qwen2.5-7B: floor(2.625 × 1024 / 224) = 12

실제 실행 환경에서는 추가 메모리와 스케줄러 제한 등이
존재하므로 위 결과는 단순화한 이론적 상한이다.

#### A-3. 8B 모델을 RTX 4090에 올리는 경우

Qwen3-8B는 BF16에서 약 15.274 GiB의 Weight 메모리를
사용하므로 KV Pool이 약 1.526 GiB만 남는다.
따라서 긴 Context 및 높은 동시성 처리에 제약이 발생한다.

해결 방법:

1. INT8 또는 INT4 양자화로 Weight 메모리를 줄인다.
2. 실행 안정성을 확인하며 mem_fraction_static을 조정한다.

#### A-4. Qwen3-8B가 MHA인 경우

KV Heads가 8개에서 32개로 증가한다고 가정한다.

KV/token = 2 × 36 × 32 × 128 × 2

= 589,824 Bytes = 576 KiB

4096 token의 요청 하나에 2.25 GiB가 필요하다.

기존 Weight를 고정하더라도 KV Pool은 약 1.526 GiB이므로
4096 token 요청의 최대 수용 개수는 0개이다.
실제 MHA 구조에서는 K/V projection Weight도 증가할 수 있다.

#### A-5. kvcalc.py 검산

실행 명령:

```bash
python3 common/kvcalc.py Qwen/Qwen3-1.7B --params-b 1.72
python3 common/kvcalc.py Qwen/Qwen3-8B --params-b 8.2
python3 common/kvcalc.py Qwen/Qwen2.5-7B-Instruct --params-b 7.61
```

Qwen2.5-7B-Instruct 검산 결과:

- KV/token: 57,344 Bytes
- Weight: 14.2 GiB
- KV Pool: 약 2.6 GiB
- 최대 저장 토큰: 49,157개

floor(49,157 / 4096) = 12개

나머지 두 모델의 실제 검산 출력도 확인한다.

### Part B. Roofline 손계산

#### B-1. Batch=1 Decode 이론 하한

RTX 4090 가정:

- BF16 연산 성능: 165 TFLOPS
- Memory Bandwidth: 1.0 TB/s
- Qwen3-1.7B Weight: 3.44 GB

Decode Time = Weight Bytes / Memory Bandwidth

= 3.44 × 10⁹ / 10¹²

= 0.00344초 = 3.44 ms

최대 처리량 = 1000 / 3.44

= 약 290.7 tokens/s

#### B-2. Compute-bound 전환점

Ridge Point = Peak Compute / Memory Bandwidth

= 165 × 10¹² / 10¹²

= 165 FLOPs/Byte

AI ≈ Batch라고 가정하면 Batch 165에서 경계에 도달하며,
그보다 큰 Batch에서는 선형 계층이 compute-bound가
될 것으로 예측한다.

#### B-3. Context 2K에서 KV 읽기량

Context Length = 2048 tokens

KV/token = 114,688 Bytes

KV 읽기량 = Batch × 2048 × 114,688 Bytes

| Batch | Weight Bytes | KV 읽기 Bytes |
|---:|---:|---:|
| 8 | 3.44 GB | 1,879,048,192 B |
| 32 | 3.44 GB | 7,516,192,768 B |
| 128 | 3.44 GB | 30,064,771,072 B |

Batch가 증가하면 Weight를 재사용할 수 있지만,
KV Cache는 요청 수에 비례하여 읽기량이 증가한다.

따라서 Attention의 메모리 접근 비용까지 고려하면
선형 계층만을 대상으로 한 AI ≈ Batch 근사는
전체 모델의 성능을 정확하게 설명하지 못할 수 있다.

### GPU 실험 전 예측

- Batch가 증가하면 Weight 재사용으로 처리량이 증가할 것으로 예상한다.
- 높은 Batch에서는 SGLang의 실행 최적화가 유리할 것으로 예상한다.
- 입력 길이가 증가하면 Prefill 연산량과 TTFT가 증가할 것으로 예상한다.
- 실제 Decode 성능은 이론적 한계보다 낮을 것으로 예상한다.


## 3. 실험 설계 — Part C

### C1. 엔진 성능 비교

- GPU: RTX 4090
- Model: Qwen/Qwen3-1.7B
- Batch: 1, 8, 32
- Input Length: 512
- Output Length: 64
- Repeat: 3

실행 명령:

```bash
bash common/stop.sh

python3 session01_fundamentals/code/manual_decode.py --out-len 64 --out results/s01_manual.csv

python3 session01_fundamentals/code/hf_generate_baseline.py --batches 1,8,32 --in-len 512 --out-len 64 --repeat 3 --out results/s01_hf.csv

bash common/launch.sh s01_compare

python3 session01_fundamentals/code/sglang_same_workload.py --batches 1,8,32 --in-len 512 --out-len 64 --repeat 3 --out results/s01_sglang.csv
```

SGLang 실험을 추가로 한 번 재실행하였다.
최종 보고서는 최신 CSV에 기록된 결과를 사용한다.

### C2. 입력 길이별 TTFT

- Input Length: 128, 512, 2048
- Output Length: 8
- Concurrency: 1
- 요청 수: 길이별 3개
- Cache Flush: 활성화

```bash
for n in 128 512 2048; do
  python3 common/loadgen.py --num 3 --concurrency 1 --flush --input-len "$n" --output-len 8 --tag "s01_${n}" --out results/s01_ttft_vs_inlen.csv
done

python3 common/logparse.py logs/server_s01_compare.log > results/s01_compare_log_summary.txt

bash common/stop.sh
```

### C3. CSV 병합 및 그래프 생성

Mac 환경에서 공식 스크립트를 사용하였다.

```bash
DEST="submissions/session01/Echo8485"

python3 session01_fundamentals/code/prepare_plots.py --manual "$DEST/results/s01_manual.csv" --hf-generate "$DEST/results/s01_hf.csv" --sglang "$DEST/results/s01_sglang.csv" --ttft "$DEST/results/s01_ttft_vs_inlen.csv" --out-dir "$DEST/results/s01_plots"

python3 common/plot.py "$DEST/results/s01_plots/s01_plot_batch.csv" --x batch --y tokens_per_s,batch_makespan_s --group scope --logx --out "$DEST/figures/s01_engines.png"

python3 common/plot.py "$DEST/results/s01_plots/s01_plot_input.csv" --x input_len --y ms --group scope --logx --out "$DEST/figures/s01_input_ttft.png"
```

## 4. 실험 결과

### 4.1 HF Manual Decode

| Batch | Prefill(ms) | Decode p50(ms) | Decode tokens/s |
|---:|---:|---:|---:|
| 1 | 28.23 | 28.557 | 34.8 |
| 8 | 99.79 | 27.707 | 285.3 |
| 32 | 482.37 | 27.828 | 1104.8 |

Batch가 1에서 32로 증가했을 때 Decode 처리량은
약 31.75배 증가하였다.

Decode step 시간은 약 28ms로 비교적 일정하게
유지되었다. 이는 Weight 재사용 효과와 일치한다.

Batch 1의 Decode step 중앙값은 28.557ms이며,
Part B의 이론 하한 3.44ms보다 약 8.30배 크다.

Attention, CPU 및 CUDA Kernel 실행, GPU 동기화 등의
추가 비용이 이론과 실측의 차이에 영향을 줄 수 있다.

### 4.2 HF generate() vs SGLang

| Batch | HF tokens/s | SGLang tokens/s | HF makespan(s) | SGLang makespan(s) | 처리량 배율 |
|---:|---:|---:|---:|---:|---:|
| 1 | 34.7 | 218.8 | 1.842 | 0.292 | 6.31x |
| 8 | 259.8 | 1166.2 | 1.971 | 0.439 | 4.49x |
| 32 | 852.7 | 2500.1 | 2.402 | 0.819 | 2.93x |

![엔진별 처리량 및 Batch Makespan](figures/s01_engines.png)

처리량 계산 공식:

tokens_per_s = batch × out_len / batch_makespan_s

HF는 모델 로딩과 입력 ID 생성을 제외한 generate()
실행 구간을 측정한다.

SGLang은 클라이언트 제출부터 마지막 HTTP 응답까지
측정한다. Batch Makespan은 개별 요청의 E2E가 아니다.

### 4.3 입력 길이별 응답 시작 시간

| Input Length | HF Prefill(ms) | SGLang TTFT p50(ms) | SGLang ITL p50(ms) |
|---:|---:|---:|---:|
| 128 | 28.56 | 16.0778 | 4.2732 |
| 512 | 30.24 | 19.6004 | 4.2946 |
| 2048 | 56.40 | 55.7268 | 4.4444 |

![입력 길이별 응답 시작 시간](figures/s01_input_ttft.png)

전체 요청 9개 중 오류는 0개이며 Cache Hit Rate는 0%였다.

HF Prefill은 모델 forward 시간이며 SGLang TTFT에는
요청 준비, 대기, HTTP, detokenize 등이 포함된다.
따라서 순수 GPU Prefill 성능의 직접 비교가 아니다.

### 4.4 원시 산출물

- [HF Manual CSV](results/s01_manual.csv)
- [HF Generate CSV](results/s01_hf.csv)
- [SGLang CSV](results/s01_sglang.csv)
- [TTFT CSV](results/s01_ttft_vs_inlen.csv)
- [Batch 그래프 입력 CSV](results/s01_plots/s01_plot_batch.csv)
- [Input 그래프 입력 CSV](results/s01_plots/s01_plot_input.csv)
- [서버 로그](logs/server_s01_compare.log)
- [서버 로그 요약](results/s01_compare_log_summary.txt)
- [실험 환경](logs/env.txt)

## 5. Part D. 실험 결과 해석

### D-1. I expected / I changed / I measured / I found

- **I expected:** Batch 증가에 따른 Weight 재사용으로 처리량이 증가하고 SGLang의 실행 최적화가 유리할 것으로 예상하였다.
- **I changed:** RTX 4090과 Qwen3-1.7B, 입력 512토큰, 출력 64토큰, 반복 3회를 고정하고 Batch를 1, 8, 32로 변경하였다.
- **I measured:** SGLang은 모든 Batch 조건에서 더 높은 처리량을 기록했으며 Batch 32에서 HF는 852.7 tokens/s, SGLang은 2500.1 tokens/s를 기록하였다.
- **I found:** HF generate() 구간과 SGLang HTTP 요청 완료 구간을 비교했을 때 SGLang의 처리량은 Batch 1, 8, 32에서 각각 6.31배, 4.49배, 2.93배 높았다.

### D-2. 성능 차이 원인 가설

1. CUDA Graph를 활용한 반복 실행 오버헤드 감소
2. 최적화된 Attention 및 GPU Kernel 사용
3. 효율적인 Batching 및 요청 스케줄링

현재 결과에서는 Decode 실행 오버헤드 감소가 가장
그럴듯한 가설이라고 판단하였다.

Batch 1에서도 약 6.31배의 성능 차이가 발생했으며,
Batch 증가에 따라 상대적인 성능 배율은 감소하였다.

이는 Batching만으로 전체 성능 차이를 설명하기
어렵다는 근거가 된다.

다만 CUDA Graph와 Kernel 최적화의 효과를 분리하는
통제 실험을 하지 않았으므로 원인을 확정할 수 없다.

또한 HF와 SGLang의 HTTP 포함 여부 및 측정 범위 차이가
남아 있는 교란 요인이다.

### D-3. 입력 길이와 TTFT 관계

입력 길이가 128에서 2048토큰으로 16배 증가하면서
SGLang TTFT 중앙값은 약 3.47배 증가하였다.

HF Prefill 시간도 28.56ms에서 56.40ms로 증가하였다.
이는 입력 길이 증가에 따른 연산량 증가와 일치하는 경향이다.

SGLang의 ITL 중앙값은 약 4.27~4.44ms 범위로
비교적 일정하게 유지되었다.

다만 입력 길이 세 지점만 측정하였으므로 미세한
성능 차이를 일반화하지 않는다.

후속 실험에서는 동일 GPU, 모델, 동시성, 캐시 조건을
유지하고 반복 횟수를 늘려 중앙값과 변동성을 확인한다.

## 6. 실험 한계

- KV Pool과 Roofline은 단순화한 이론값이다.
- Manual Decode는 전체 요청 처리량과 측정 범위가 다르다.
- HF generate()와 SGLang의 HTTP 포함 여부가 다르다.
- HF Prefill과 SGLang TTFT는 서로 다른 측정 지표이다.
- 최적화 요소별 독립적인 기여도는 검증하지 않았다.
- SGLang의 peak_mem_gib는 기록되지 않았다.
- 반복별 개별 결과가 아닌 저장된 요약 CSV를 사용하였다.
- 다른 GPU와 모델에도 동일한 배율이 나타난다고 일반화할 수 없다.

## 7. GPU 사용 기록

- GPU: RTX 4090 1장
- 날짜: 2026-12-02
- 시간대: KST (UTC+9)
- 목표 예산: $0.90
- 실제 시작 및 종료 시각: Billing 확인 필요
- 시간당 단가: Billing 확인 필요
- 실제 사용 비용: Billing 확인 필요

Billing Explorer의 데이터 반영 지연으로 실제 비용은
확인 후 추가한다.

[GPU 사용 기록 CSV](gpu_usage_log.csv)

## 참고 자료

- https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json
- https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json
- https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json
