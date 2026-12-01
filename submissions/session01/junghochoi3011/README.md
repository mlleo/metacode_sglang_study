# Session 01 과제 - 최정호 / junghochoi3011

(Part C, D는 과제용 Pod에서 측정하고 나서 채울 예정)

## 0. 한 줄 요약

> Qwen3-1.7B / RTX 4090에서 HF 수동 decode는 batch를 1에서 32로 늘려도 step 시간이 26.4ms → 27.0ms로 거의 안 변했고 처리량은 37 → 1153 tok/s로 약 31배 늘었다. (C1 결과 나오면 수정)

## 1. 실험 환경

수업 실습 때 Pod (`logs/env_lab.txt`)

```text
date: 2026-11-30T12:24:56+00:00
NVIDIA GeForce RTX 4090, 24564 MiB, 595.112.07
sglang 0.5.23
torch 2.14.1+cu130 cuda 13.0
model: Qwen/Qwen3-1.7B
runpod_pod_id: 497mtlm6awb1lx
```

서버 실행 명령

```bash
# 수업 실습 (logs/server_baseline.log 첫 줄)
python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --host 127.0.0.1 --port 30000 --log-level info
# 과제 C1, C2 (logs/server_s01_compare.log) - 측정 후 추가
```

---

## 2. Part A - KV cache 손계산

사용한 식

- KV/token = 2(K,V) × layers × kv_heads × head_dim × 2 byte(BF16)
- weights = 전체 파라미터 수 × 2 byte, GiB는 2^30 = 1,073,741,824로 나눔
- 파라미터 수는 Qwen3-1.7B는 수업에서 정한 1.72B, Qwen3-8B는 모델카드 8.2B, Qwen2.5-7B-Instruct는 모델카드 7.61B

| 모델 | layers | q heads | kv heads | head_dim | KV / token (BF16) | weights (BF16) |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json) | 28 | 16 | 8 | 128 | 112 KiB | 3.20 GiB |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) | 36 | 32 | 8 | 128 | 144 KiB | 15.27 GiB |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) | 28 | 28 | 4 | 128 | 56 KiB | 14.17 GiB |

Qwen2.5-7B-Instruct는 config.json에 head_dim이 없어서 hidden_size / num_attention_heads = 3584 / 28 = 128로 구했다.

### 손계산 과정

KV / token

| 모델 | 식 | bytes | KiB |
|---|---|---:|---:|
| Qwen3-1.7B | 2 × 28 × 8 × 128 × 2 | 114,688 | 112 |
| Qwen3-8B | 2 × 36 × 8 × 128 × 2 | 147,456 | 144 |
| Qwen2.5-7B-Instruct | 2 × 28 × 4 × 128 × 2 | 57,344 | 56 |

weights

| 모델 | 파라미터 | 식 | bytes | GiB |
|---|---:|---|---:|---:|
| Qwen3-1.7B | 1.72B | 1.72×10^9 × 2 | 3.44×10^9 | 3.20 |
| Qwen3-8B | 8.2B | 8.2×10^9 × 2 | 16.4×10^9 | 15.27 |
| Qwen2.5-7B-Instruct | 7.61B | 7.61×10^9 × 2 | 15.22×10^9 | 14.17 |

Qwen3-1.7B는 `common/kvcalc.py`로도 돌려봤는데 112.0 KiB/token, 3.2 GiB로 같게 나왔다.

### A-1. 4090에서 KV pool, 4096 token 요청 몇 개 들어가는지

24 GiB × 0.7 = 16.8 GiB에서 weight를 빼면 KV pool이고, 요청 하나는 4096 × KV/token이다.

| 모델 | KV pool 식 | KV pool | 요청 1개 식 | 요청 1개 | pool / 요청 | 요청 수 |
|---|---|---:|---|---:|---:|---:|
| Qwen3-1.7B | 16.8 − 3.20 | 13.60 GiB | 4096 × 112 KiB | 0.4375 GiB | 31.1 | 31개 |
| Qwen3-8B | 16.8 − 15.27 | 1.53 GiB | 4096 × 144 KiB | 0.5625 GiB | 2.7 | 2개 |
| Qwen2.5-7B-Instruct | 16.8 − 14.17 | 2.63 GiB | 4096 × 56 KiB | 0.2188 GiB | 12.0 | 12개 |

1.7B는 31개가 들어간다. 근데 실습 3에서 서버 로그를 보면 실제 KV pool이 121,149 token이었고 이걸로 계산하면 121,149 / 4096 = 29.6이라 29개다. 손계산(약 127,291 token)의 95% 정도인데 activation이나 CUDA graph 쪽에서 메모리를 더 쓰는 것 같다.
8B는 weight만 15GB가 넘어서 pool이 1.5 GiB밖에 안 남고 2개가 끝이다. Qwen2.5-7B도 weight는 비슷한데 kv heads가 4개라서 token당 KV가 56 KiB밖에 안 돼서 12개까지 들어간다. 모델 크기가 비슷해도 kv heads 수에 따라 차이가 꽤 크다.

### A-2. 8B를 BF16으로 4090에 올리면

일단 15.27 GiB라서 24GB에 올라가긴 한다. 그런데 0.7 기준으로 KV pool이 1.5 GiB(약 11K token)밖에 안 남아서 4096 token 요청을 2개밖에 동시에 못 돌린다. batch를 키울 수가 없으니 처리량이 안 나오고 긴 요청이 몰리면 대기하거나 메모리가 부족할 것 같다.

해결 방법은 두 가지 생각해봤다.
1. 양자화. weight를 FP8이나 INT4로 줄이면 그만큼 KV pool이 늘어난다. KV cache도 FP8로 저장하면 token당 KV가 144 → 72 KiB로 절반이 된다.
2. 메모리를 더 쓰기. mem_fraction_static을 0.9로 올리거나 GPU 2장으로 tensor parallel을 해서 weight를 나눠 올린다.

각 방법을 썼을 때 4096 token 요청이 몇 개 들어가는지 계산해봤다. (INT4는 scale 같은 부가 데이터는 빼고 0.5 byte/param으로 근사)

| 경우 | weights 식 | weights | KV pool 식 | KV pool | 요청 1개 | 요청 수 |
|---|---|---:|---|---:|---:|---:|
| 지금 (BF16, 0.7) | 8.2×10^9 × 2 | 15.27 GiB | 16.8 − 15.27 | 1.53 GiB | 0.5625 GiB | 1.53 / 0.5625 = 2.7 → 2개 |
| 1. FP8 weight | 8.2×10^9 × 1 | 7.64 GiB | 16.8 − 7.64 | 9.16 GiB | 0.5625 GiB | 9.16 / 0.5625 = 16.3 → 16개 |
| 1. INT4 weight | 8.2×10^9 × 0.5 | 3.82 GiB | 16.8 − 3.82 | 12.98 GiB | 0.5625 GiB | 12.98 / 0.5625 = 23.1 → 23개 |
| 1. FP8 weight + FP8 KV | 8.2×10^9 × 1 | 7.64 GiB | 16.8 − 7.64 | 9.16 GiB | 4096 × 72 KiB = 0.2813 GiB | 9.16 / 0.2813 = 32.6 → 32개 |
| 2. mem_fraction 0.9 | 8.2×10^9 × 2 | 15.27 GiB | 24 × 0.9 − 15.27 | 6.33 GiB | 0.5625 GiB | 6.33 / 0.5625 = 11.3 → 11개 |
| 2. TP 2장 (0.7) | 15.27 / 2 (GPU당) | 7.64 GiB | (16.8 − 7.64) × 2 | 18.33 GiB | 0.5625 GiB | 18.33 / 0.5625 = 32.6 → 32개 |

양자화가 GPU를 더 안 써도 되니까 제일 현실적인 것 같고, mem_fraction을 0.9까지 올리는 건 activation이나 CUDA graph 쓸 메모리가 부족해질 수 있어서 위험할 것 같다.

### A-3. Qwen3-8B가 MHA였다면 (kv heads = 32)

| 항목 | 식 | 값 |
|---|---|---:|
| KV / token | 2 × 36 × 32 × 128 × 2 | 589,824 B = 576 KiB |
| 요청 1개 | 4096 × 576 KiB | 2.25 GiB |
| 요청 수 | 1.53 / 2.25 | 0.68 → 0개 |

kv heads가 8 → 32로 4배가 되니까 KV도 4배가 되고, 요청 하나가 2.25 GiB라 pool 1.53 GiB에 하나도 안 들어간다(pool 전체가 약 2,778 token). 지금 Qwen3-8B는 GQA라서 q head 4개가 kv head 1개를 같이 쓰니까 KV가 1/4로 줄어서 그나마 2개가 들어가는 거다.

---

## 3. Part B - Roofline 손계산

가정: BF16 165 TFLOPS, 대역폭 1.0 TB/s, ridge = 165 FLOP/byte
Qwen3-1.7B weight 3.44×10^9 B, KV/token 114,688 B

### B-1. batch=1 decode 이론 하한

| 항목 | 식 | 값 |
|---|---|---:|
| step 하한 | 3.44×10^9 B / 1.0×10^12 B/s | 3.44 ms |
| 최대 token/s | 1 / 3.44 ms | 약 291 tok/s |

manual_decode.py는 대역폭을 1008 GB/s로 잡아서 3.41 ms라고 나왔다. 실습 1에서 HF 수동 decode batch 1 step이 26.4 ms였으니까 하한보다 7.7배 느렸고, SGLang ITL p50은 4.19 ms로 하한의 1.2배 정도였다.

### B-2. 몇 batch부터 compute-bound가 되나

| 항목 | 식 |
|---|---|
| FLOPs | 2 × P × B |
| bytes (weight 1번 읽기) | 2 × P |
| AI | (2·P·B) / (2·P) = B |

AI ≈ B니까 ridge 165를 넘는 B ≈ 165부터 compute-bound가 된다. 확인해보면 2 × 1.72×10^9 × 165 / 165×10^12 = 3.44 ms로 메모리 시간이랑 같아진다.

### B-3. context 2K 요청 B개일 때 KV 읽기

요청 하나의 KV = 2048 × 114,688 B = 234,881,024 B ≈ 0.235 GB

| B | weight bytes | KV bytes (B × 0.235 GB) | KV / weight | step 하한 ((weight+KV) / 1TB/s) | 최대 tok/s | AI |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3.44 GB | 1.88 GB | 0.55 | 5.32 ms | 약 1,504 | 5.2 |
| 32 | 3.44 GB | 7.52 GB | 2.18 | 10.96 ms | 약 2,921 | 10.0 |
| 128 | 3.44 GB | 30.07 GB | 8.74 | 33.50 ms | 약 3,820 | 13.1 |

B-2에서는 weight만 생각했는데 실제로는 KV도 같이 읽어야 한다. weight는 batch 전체가 한 번 읽고 같이 쓰지만 KV는 요청마다 따로라서 B가 커지면 KV 읽는 양도 그만큼 늘어난다. B=32만 돼도 KV가 weight의 2배가 넘고 B=128이면 거의 9배라 step 시간 대부분이 KV 읽는 시간이다.
그래서 AI도 B를 키워도 3.44 / 0.235 = 약 14.6 이상 안 올라가고 165 근처도 못 간다. 결국 2K context에서는 B를 아무리 키워도 memory-bound이고, B를 8 → 128로 16배 늘려도 처리량은 2.5배밖에 안 늘어난다.
그리고 B=128이면 128 × 2048 = 262,144 token인데 실제 KV pool이 121,149 token이라 애초에 안 들어간다(2K 요청은 59개까지). 여기에 attention 연산, sampling, kernel launch 시간까지 있어서 실제로는 더 느릴 거다.

---

## 4. Part C - 측정

### C-1. 질문과 예측 (실행 전 작성)

| 질문 | 예측 | 근거 |
|---|---|---|
| batch 1에서 SGLang이 HF generate()보다 빠른가? | SGLang이 5배 정도 빠를 것 | 실습 때 SGLang ITL 4.19ms, HF 수동 step 26.4ms였음 |
| batch 32에서도 차이가 그대로인가? | 2~4배로 줄어들 것 | 둘 다 batch 키우면 weight 공유 효과를 받으니까 |
| 입력 128 → 2048일 때 TTFT | SGLang 15ms → 40ms 정도 | prefill은 입력 길이에 따라 늘어남. 실습 1 HF prefill이 30.8 → 54.1ms |

### C-2. 실험 설계

- 고정: RTX 4090 1장, Qwen3-1.7B BF16, 입력 512, 출력 64, 반복 3회, 같은 Pod
- 바꾼 것: C1은 엔진(HF generate() / SGLang)이랑 batch(1, 8, 32), C2는 입력 길이(128, 512, 2048)
- HF 돌릴 때는 서버를 끄고 GPU 혼자 쓰게 함. C2는 --flush, concurrency 1, 조건마다 3번
- 실행한 명령

```bash
# C1 HF generate() (서버 끈 상태)
bash common/stop.sh
python3 session01_fundamentals/code/hf_generate_baseline.py \
  --batches 1,8,32 --in-len 512 --out-len 64 --repeat 3 \
  --out results/s01_hf.csv

# C1 SGLang
bash common/launch.sh s01_compare
python3 session01_fundamentals/code/sglang_same_workload.py \
  --batches 1,8,32 --in-len 512 --out-len 64 --repeat 3 \
  --out results/s01_sglang.csv

# C2 입력 길이 → TTFT
for n in 128 512 2048; do
  python3 common/loadgen.py --num 3 --concurrency 1 --flush \
    --input-len "$n" --output-len 8 \
    --tag "s01_${n}" --out results/s01_ttft_vs_inlen.csv
done
python3 common/logparse.py logs/server_s01_compare.log > results/s01_compare_log_summary.txt
bash common/stop.sh

# C3 그래프 (로컬)
python3 session01_fundamentals/code/prepare_plots.py \
  --manual results/s01_manual.csv --hf-generate results/s01_hf.csv \
  --sglang results/s01_sglang.csv --ttft results/s01_ttft_vs_inlen.csv \
  --out-dir results/s01_plots
python3 common/plot.py results/s01_plots/s01_plot_batch.csv \
  --x batch --y tokens_per_s,batch_makespan_s --group scope --logx \
  --out figures/s01_engines.png
python3 common/plot.py results/s01_plots/s01_plot_input.csv \
  --x input_len --y ms --group scope --logx \
  --out figures/s01_input_ttft.png
```

### C-3. 결과

실습 1 HF 수동 decode (`results/s01_manual.csv`, 수업 Pod)

| experiment | batch | in_len | prefill (ms) | decode step p50 (ms) | decode tok/s | peak mem (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| batch | 1 | 512 | 31.94 | 26.41 | 37.0 | 3.30 |
| batch | 8 | 512 | 102.65 | 28.42 | 285.5 | 3.85 |
| batch | 32 | 512 | 493.44 | 27.02 | 1152.7 | 5.78 |
| inlen | 1 | 128 | 30.84 | 27.46 | 36.8 | 3.23 |
| inlen | 1 | 512 | 27.03 | 27.90 | 36.4 | 3.30 |
| inlen | 1 | 2048 | 54.13 | 28.23 | 35.9 | 3.53 |
| nocache | 1 | 512 | 25.69 | 29.85 | 34.0 | 3.24 |

C1 HF generate() vs SGLang (`results/s01_hf.csv`, `results/s01_sglang.csv`) - 측정 후 작성

| batch | HF tokens/s | HF makespan (s) | SGLang tokens/s | SGLang makespan (s) | 배율 |
|---:|---:|---:|---:|---:|---:|
| 1 | | | | | |
| 8 | | | | | |
| 32 | | | | | |

tokens_per_s = batch × out_len / batch_makespan_s. HF는 모델 로딩이랑 입력 만드는 시간 빼고 generate() 구간만 잰 거고, SGLang은 클라이언트에서 보낸 시점부터 마지막 HTTP 응답까지라 범위가 다르다.

C2 입력 길이 → TTFT (`results/s01_ttft_vs_inlen.csv`) - 측정 후 작성

| input_len | HF manual prefill (ms) | SGLang TTFT median (ms) |
|---:|---:|---:|
| 128 | 30.84 | |
| 512 | 27.03 | |
| 2048 | 54.13 | |

![batch → 처리량과 makespan](figures/s01_engines.png)

그래프 1: batch별 처리량이랑 batch makespan (makespan은 batch 전체 끝나는 시간이고 요청 하나의 E2E가 아님)

![입력 길이 → 응답 시작 시간](figures/s01_input_ttft.png)

그래프 2: HF manual prefill vs SGLang TTFT. SGLang 쪽은 요청 준비, 대기, HTTP, detokenize까지 들어가 있어서 순수 GPU prefill끼리 비교한 건 아님

---

## 5. Part D - 해석

### D-1. I expected / I changed / I measured / I found

- I expected: batch 1에서는 SGLang이 HF generate()보다 5배 정도 빠르고 batch 32에서는 2~4배 정도로 차이가 줄어들 거라고 생각했다.
- I changed: 같은 Pod에서 엔진이랑 batch(1, 8, 32)만 바꾸고 입력 512, 출력 64, 3회 반복은 그대로 뒀다.
- I measured: (측정 후 작성)
- I found: (측정 후 작성)

### D-2. 빨랐던 엔진의 원인 가설 (측정 후 수정)

1. CUDA graph - HF는 decode step마다 커널을 하나씩 launch하는데 SGLang은 graph로 한 번에 실행해서 CPU overhead가 없다. 실습 서버 로그에 `cuda graph: True`가 찍혀 있었고, HF step이 하한의 7.7배였던 거에 비해 SGLang ITL은 4.19ms였다.
2. 커널 차이 - SGLang은 FlashInfer attention, sampling 커널을 써서 같은 연산도 더 빠를 수 있다.
3. batching 방식 - HF는 padding을 넣어서 batch를 만드는데 SGLang은 padding 없이 이어 붙이고 스케줄링도 GPU 연산이랑 겹쳐서 한다.

제일 그럴듯한 건 1번이라고 생각한다. (batch 1에서 차이가 제일 크고 batch가 커질수록 줄어들면 맞을 것 같다. launch overhead는 step마다 거의 일정하니까 batch가 작을 때 비중이 크다.)

남은 교란: SGLang은 HTTP 왕복이랑 JSON 처리 시간까지 들어가 있고 HF는 없다. 이건 오히려 SGLang한테 불리한 조건이다. SGLang offline engine으로 재면 이 차이를 없앨 수 있을 것 같다.

### D-3. 그래프 2 - 입력이 길어지면

HF prefill은 입력이 128 → 2048로 16배 늘었는데 30.8 → 54.1ms로 1.8배 정도밖에 안 늘었다. 입력이 짧을 때는 고정 overhead가 대부분인 것 같다. 128이랑 512는 순서가 뒤집혀 있는데(30.8 vs 27.0ms) 점이 3개밖에 없어서 이건 의미 있다고 보기 어렵다.
SGLang TTFT: (측정 후 작성)
다음에 다시 한다면 같은 길이를 5번 이상 반복해서 중앙값을 보고, 4K, 8K도 넣어서 입력이 길 때 비례해서 늘어나는지 확인해보고 싶다.

---

## 6. 한계

- HF는 Python 함수 구간이고 SGLang은 HTTP까지 포함이라 배율이 엔진 자체 성능 차이라고 할 수는 없다.
- 반복이 3번뿐이고 Pod도 하나만 써서 편차를 말하기는 어렵다.
- 실습 1(s01_manual.csv)이랑 C1, C2는 다른 Pod에서 잰 거라 같은 4090이어도 차이가 있을 수 있다.
- Part B는 대역폭을 100% 쓴다고 가정한 하한이라 attention 연산이나 launch 시간은 안 들어가 있다.

## 7. GPU 사용 기록

`gpu_usage_log.csv` 참고

| 날짜 | GPU | 시작 | 종료 | 단가 ($/h) | 비용 | 한 일 |
|---|---|---|---|---:|---:|---|
| 2026-11-30 | RTX 4090 (Secure, EU-CZ-1) | | | 0.90 | | 수업 실습 0, 1, 3, 5 |
| | RTX 4090 | | | | | 과제 C1, C2 |
