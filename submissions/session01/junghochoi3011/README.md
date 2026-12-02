# Session 01 과제 — 최정호 / junghochoi3011

## 0. 한 줄 요약
> (측정 후 작성)

## 1. 실험 환경

```text
date: 2026-11-30T12:24:56+00:00
NVIDIA GeForce RTX 4090, 24564 MiB, 595.112.07
sglang 0.5.23
torch 2.14.1+cu130 cuda 13.0
model: Qwen/Qwen3-1.7B
runpod_pod_id: 497mtlm6awb1lx
```

서버 실행 명령:

```bash
python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --host 127.0.0.1 --port 30000 --log-level info
```

## 2. 질문과 예측 (실행 전에 작성!)

| 질문 | 예측 (숫자로) | 근거 |
|---|---|---|
| batch 1, 8, 32에서 SGLang / HF 처리량 비율은? | batch 1에서 5배 정도로 제일 크고 batch 32에서는 2~4배로 줄어들 것이다 | 실습 때 HF 수동 decode step이 26.4ms, SGLang ITL이 4.19ms였다. batch가 커지면 HF도 weight를 같이 쓰는 효과를 받으니까 차이가 줄 것 같다 |
| 입력 128 → 2048에서 SGLang TTFT는? | 15ms → 40ms 정도 | prefill은 입력 길이에 따라 늘어난다. 실습 1 HF prefill이 30.8 → 54.1ms였다 |

## 3. 실험 설계

- 고정한 것: Qwen3-1.7B (BF16), RTX 4090 1장, 입력 512토큰, 출력 64토큰
- 바꾼 것: batch 크기 (1, 8, 32). 입력 길이 실험은 128, 512, 2048
- 반복 횟수 / warm-up: 조건마다 3회. HF 잴 때는 서버를 끄고 GPU를 혼자 쓰게 했다
- 실행한 명령 (Pod):

```bash
bash common/stop.sh
python3 session01_fundamentals/code/manual_decode.py --out-len 64 --out results/s01_manual.csv
python3 session01_fundamentals/code/hf_generate_baseline.py --batches 1,8,32 --in-len 512 --out-len 64 --repeat 3 --out results/s01_hf.csv
bash common/launch.sh s01_compare
python3 session01_fundamentals/code/sglang_same_workload.py --batches 1,8,32 --in-len 512 --out-len 64 --repeat 3 --out results/s01_sglang.csv
for n in 128 512 2048; do
  python3 common/loadgen.py --num 3 --concurrency 1 --flush --input-len "$n" --output-len 8 --tag "s01_${n}" --out results/s01_ttft_vs_inlen.csv
done
python3 common/logparse.py logs/server_s01_compare.log > results/s01_compare_log_summary.txt
bash common/stop.sh
```

- 그래프 (로컬 Git Bash, `.venv`):

```bash
D=submissions/session01/junghochoi3011
python session01_fundamentals/code/prepare_plots.py --manual $D/results/s01_manual.csv --hf-generate $D/results/s01_hf.csv --sglang $D/results/s01_sglang.csv --ttft $D/results/s01_ttft_vs_inlen.csv --out-dir $D/results/s01_plots
python common/plot.py $D/results/s01_plots/s01_plot_batch.csv --x batch --y tokens_per_s,batch_makespan_s --group scope --logx --out $D/figures/s01_engines.png
python common/plot.py $D/results/s01_plots/s01_plot_input.csv --x input_len --y ms --group scope --logx --out $D/figures/s01_input_ttft.png
```

## 4. 결과

### Part A. KV cache 손계산

토큰당 KV = 2(K, V) × layers × kv heads × head_dim × 2바이트(BF16), 가중치 = 전체 파라미터 수 × 2바이트로 계산했다. GiB는 2^30으로 나눴다. Qwen2.5-7B-Instruct는 config에 head_dim이 없어서 3584 ÷ 28 = 128로 구했다.

| 모델 | layers | q heads | kv heads | head_dim | KV / token (BF16) | weights (BF16) |
|---|---:|---:|---:|---:|---|---|
| Qwen3-1.7B | 28 | 16 | 8 | 128 | 2 × 28 × 8 × 128 × 2 = 114,688 B (112 KiB) | 1.72 × 10⁹ × 2 = 3.44 GB (3.20 GiB) |
| Qwen3-8B | 36 | 32 | 8 | 128 | 2 × 36 × 8 × 128 × 2 = 147,456 B (144 KiB) | 8.2 × 10⁹ × 2 = 16.4 GB (15.27 GiB) |
| Qwen2.5-7B-Instruct | 28 | 28 | 4 | 128 | 2 × 28 × 4 × 128 × 2 = 57,344 B (56 KiB) | 7.61 × 10⁹ × 2 = 15.22 GB (14.17 GiB) |

#### A1. KV pool이랑 4096토큰 요청 수

24 GiB × 0.7 = 16.8 GiB에서 가중치를 빼면 KV pool이다.

| 모델 | KV pool | 요청 1개 (4096 × KV/token) | 요청 수 |
|---|---|---|---:|
| Qwen3-1.7B | 16.8 − 3.20 = 13.60 GiB | 4096 × 112 KiB = 0.4375 GiB | 31개 |
| Qwen3-8B | 16.8 − 15.27 = 1.53 GiB | 4096 × 144 KiB = 0.5625 GiB | 2개 |
| Qwen2.5-7B-Instruct | 16.8 − 14.17 = 2.63 GiB | 4096 × 56 KiB = 0.2188 GiB | 12개 |

실습 때 서버 로그에서 1.7B의 실제 KV pool은 121,149토큰이었고 이걸로 하면 29개다. 7B는 8B랑 가중치가 비슷한데 kv heads가 4개라 12개까지 들어간다.

#### A2. 8B 모델을 BF16으로 올리면

가중치 15.27 GiB는 올라가긴 하는데 KV pool이 1.53 GiB밖에 안 남아서 4096토큰 요청을 2개밖에 못 담는다. 가중치를 양자화하거나 mem_fraction_static을 올리면 KV 공간이 늘어난다.

| 방법 | KV pool | 요청 수 |
|---|---|---:|
| 그대로 (BF16, 0.7) | 16.8 − 15.27 = 1.53 GiB | 2개 |
| FP8 가중치 | 16.8 − 7.64 = 9.16 GiB | 16개 |
| mem_fraction_static 0.9 | 21.6 − 15.27 = 6.33 GiB | 11개 |

#### A3. Qwen3-8B가 MHA였다면

kv heads가 8 → 32라 토큰당 KV가 2 × 36 × 32 × 128 × 2 = 589,824 B (576 KiB)로 4배가 된다. 요청 하나에 4096 × 576 KiB = 2.25 GiB가 필요해서 1.53 GiB pool에는 4096토큰 요청이 0개 들어간다.

### Part B. Roofline 손계산

#### B1. batch=1 decode 이론 하한

| | 식 | 값 |
|---|---|---:|
| 메모리 시간 | 3.44 × 10⁹ B ÷ 10¹² B/s | 3.44 ms |
| 연산 시간 | 2 × 1.72 × 10⁹ ÷ 165 × 10¹² | 0.021 ms |
| 최대 처리량 | 1 ÷ 3.44 ms | 약 291 token/s |

메모리 시간이 훨씬 커서 3.44 ms가 하한이다. 실습 1의 HF step 26.4 ms는 이것의 7.7배였다.

#### B2. compute-bound가 되는 batch

ridge = 165 TFLOPS ÷ 1.0 TB/s = 165 FLOP/byte. linear만 보면 AI ≈ batch라서 batch 165부터 compute-bound가 된다.

#### B3. 2K context에서 KV 읽기

요청 하나 KV = 2,048 × 114,688 B = 234,881,024 B

| batch | 가중치 읽기 (bytes) | KV 읽기 (bytes) | KV / 가중치 |
|---:|---:|---:|---:|
| 8 | 3,440,000,000 | 1,879,048,192 | 0.55배 |
| 32 | 3,440,000,000 | 7,516,192,768 | 2.18배 |
| 128 | 3,440,000,000 | 30,064,771,072 | 8.74배 |

가중치는 batch가 같이 읽지만 KV는 요청마다 따로 읽어서 batch에 비례해 늘어난다. batch 32에서 이미 KV가 가중치보다 많고, AI도 3.44 ÷ 0.235 ≈ 14.6을 못 넘어서 165까지 못 간다. 그래서 B2처럼 batch 165에서 compute-bound가 된다는 건 실제 decode에는 잘 안 맞는다.

### Part C. 측정

#### C1. HF generate() vs SGLang

| batch | HF (tokens/s) | SGLang (tokens/s) | SGLang / HF |
|---:|---:|---:|---:|
| 1 | | | |
| 8 | | | |
| 32 | | | |

![batch 크기별 HF와 SGLang 처리량](figures/s01_engines.png)

입력 512, 출력 64. HF는 `generate()` 구간만, SGLang은 요청 보내고 마지막 HTTP 응답 받을 때까지 쟀다. makespan은 batch 전체가 끝나는 시간이라 요청 하나의 E2E와는 다르다.

#### C2. 입력 길이별 응답 시작 시간

| 입력 토큰 수 | HF prefill (ms) | SGLang TTFT (ms) |
|---:|---:|---:|
| 128 | | |
| 512 | | |
| 2,048 | | |

![입력 길이별 prefill과 TTFT](figures/s01_input_ttft.png)

HF는 prefill forward 시간만 잰 거고 SGLang은 HTTP 요청 보내고 첫 토큰 받을 때까지라 둘이 같은 걸 잰 건 아니다.

#### 원본 파일

- [s01_manual.csv](results/s01_manual.csv), [s01_hf.csv](results/s01_hf.csv), [s01_sglang.csv](results/s01_sglang.csv), [s01_ttft_vs_inlen.csv](results/s01_ttft_vs_inlen.csv)
- [s01_compare_log_summary.txt](results/s01_compare_log_summary.txt), [server_s01_compare.log](logs/server_s01_compare.log), [env.txt](logs/env.txt)
- 그래프 입력: [s01_plot_batch.csv](results/s01_plots/s01_plot_batch.csv), [s01_plot_input.csv](results/s01_plots/s01_plot_input.csv)

## 5. 해석 — Part D

### D1. I expected / I changed / I measured / I found

- **I expected**: batch 1에서 SGLang이 5배 정도 빠르고 batch가 커질수록 차이가 줄어들 거라고 생각했다
- **I changed**: 입력 512, 출력 64는 고정하고 batch만 1, 8, 32로 바꿨다
- **I measured**: (측정 후 작성)
- **I found**: (측정 후 작성)

### D2. 왜 그런 결과가 나왔는가

가설은 세 가지다. (1) SGLang은 CUDA graph로 decode step을 한 번에 실행해서 커널 launch 비용이 없다. (2) FlashInfer 같은 최적화 커널을 쓴다. (3) padding 없이 batching한다. 실습 서버 로그에 `cuda graph: True`가 있었고 HF step이 이론 하한의 7.7배였던 걸 보면 (1)이 제일 클 것 같다. 남은 교란은 SGLang 쪽에 HTTP 시간이 들어간다는 것이다.

### D3. 입력 길이가 길어지면

(측정 후 작성). 점이 3개뿐이라 다음엔 같은 길이를 5번 이상 반복하고 4K, 8K도 넣어볼 것이다.

## 6. 한계
- 이 실험으로 말할 수 없는 것: 배치 전체 시간만 재서 prefill과 decode 중 어디서 차이가 났는지는 알 수 없다. 반복도 3번뿐이다.

## 7. GPU 사용 기록

| 날짜 | GPU | 시작 | 종료 | 단가 ($/h) | 비용 | 한 일 |
|---|---|---|---|---:|---:|---|
| 2026-11-30 | RTX 4090 | | | 0.90 | | 수업 실습 (setup, manual_decode, 첫 서버) |
| | RTX 4090 | | | 0.90 | | 과제 C1, C2 |
