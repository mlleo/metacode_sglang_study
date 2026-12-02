# metacode_sglang_study

## 📌 Session 01: Baseline 벤치마크 결과 제출

### 1. 실험 환경 및 첨부 산출물
- **모델:** `Qwen/Qwen2.5-1.5B-Instruct` (`use_cache=False`, 순수 `forward` 루프)
- **실행 환경:** `<CPU (torch.float32) 또는 GPU 모델명 (torch.float16)>`
- **입력 / 출력 설정:** `--input-len 128` / `--max-new-tokens 64`
- **제출 파일 (`session01-baseline/`):**
  - `benchmark_results.csv`
  - `benchmark_results.json`
  - `baseline_summary.png`

---

### 2. Observation (5줄 요약)
1. **Decode 구간 병목 집중:** Experiment A(`batch=1`) 기준 Prefill은 2.0132초로 짧은 반면, Decode가 144.1227초를 차지해 전체 응답 시간의 약 98.62%가 순차 토큰 생성에 집중되었습니다.
2. **배치 크기 증가에 따른 처리량 변화:** 배치 크기를 `1 → 4 → 8`로 늘릴 때 총 처리량(`tokens_per_sec`)은 0.44 → 0.46 → 0.47 tok/s로 변하며, 동시 처리 효율 증가와 연산 부하 간 트레이드오프가 나타났습니다.
3. **요청당 레이턴시 증가:** 배치가 커질수록 한 스텝당 연산량이 늘어나 전체 소요 시간(`total_latency_sec`)과 요청당 평균 지연 시간(`avg_latency_per_req_sec`) 모두 함께 증가했습니다.
4. **KV 캐시 미사용(`use_cache=False`)의 재계산 비용:** 매 디코딩 스텝마다 이전 토큰 전체를 다시 `forward` 통과시키면서 출력 토큰 수가 늘어날수록 연산량이 누적 증가했습니다.
5. **하드웨어/정밀도 영향:** `<CPU float32 환경에서는 병렬 연산 한계로 초당 토큰 수가 매우 낮게 측정되었으며 / GPU 환경에서는 피크 메모리 peak_gpu_mem_mb가 X MB 수준으로 기록되었습니다>`.

---

### 3. 생각해볼 것 3가지 정리

#### Q1. 배치 크기(`batch_size`)가 커질 때 레이턴시와 처리량(`tokens_per_sec`)은 어떻게 변하는가?
- **처리량(`tokens_per_sec`):** 여러 요청의 행렬 연산을 한 번에 묶어 처리하므로 단일 요청 대비 전체 시스템의 초당 토큰 생성량(Throughput)은 증가할 수 있습니다(단, CPU나 메모리 대역폭 포화 지점 이후에는 증가폭이 둔화됩니다).
- **레이턴시(`latency`):** 한 스텝에서 처리해야 할 텐서 크기가 커지고 가장 늦게 끝나는 시퀀스를 기다려야 하므로 개별 요청이 체감하는 대기 시간(Latency)은 길어집니다.

#### Q2. 프롬프트(`input_tokens`)가 길 때와 출력(`output_tokens`)이 길 때, 각각 어디에서 병목이 커지는가?
- **프롬프트가 길 때 (`Prefill` 병목):** 입력 토큰 전체를 한 번에 병렬 처리하므로 어텐션 연산($O(N^2)$)과 활성화 메모리 사용량이 급증해 첫 토큰 생성 시간(TTFT)이 크게 늘어납니다.
- **출력이 길 때 (`Decode` 병목):** 토큰을 한 개씩 순차적으로 생성하는 루프 횟수가 늘어나며, 특히 KV 캐시가 없는 베이스라인에서는 매 스텝 전체 길이를 다시 계산해야 해 전체 생성 시간이 기하급수적으로 길어집니다.

#### Q3. 추론 엔진 없이 순수 `forward → logits → sample → append token` 루프로 돌릴 때 어떤 비효율이 생기는가?
- **중복 연산(KV Cache 부재):** 이미 계산이 끝난 이전 토큰들의 Key/Value 상태를 재사용하지 않고 매 스텝 처음부터 다시 계산합니다.
- **정적 배치 한계(Continuous Batching 부재):** 배치 내 한 요청이 먼저 끝나도 가장 긴 요청이 끝날 때까지 패딩(Padding) 상태로 자원을 점유합니다.
- **메모리 단편화(PagedAttention 부재):** 시퀀스 길이에 맞춰 연속된 메모리 블록을 미리 크게 잡아야 해 VRAM 낭비와 OOM(메모리 부족) 위험이 커집니다.