# SGLang 최적화 최종 프로젝트 — mixed 트랙



박채윤 (`cypark7`) · 배정 seed `2027`



## 실험 요약

4차시에서 긴 문서가 들어왔을 때 채팅 출력이 크게 끊기는 현상을 봤다. 처음에는 문서 prefill이 연속 실행된 것이 원인이라고 생각했지만, 멘토님 피드백을 받고 로그를 다시 보니 큰 지연은 첫 청크에 집중돼 있었다. 그래서 이번에는 최장 공백의 크기와 함께, 그 공백이 문서 요청의 어느 시점에 발생했는지 확인했다.

문서 prefill을 더 작은 청크로 나누면 채팅 출력 공백을 줄일 수 있을 것으로 보고, 제공 설정 `mixed_chunk`에서 청크 크기를 1,024토큰에서 512토큰으로 줄인 `mixed_512`를 만들었다. 먼저 seed 11에서 세 설정을 비교한 뒤, baseline과 `mixed_512`를 standard·stress의 seed 22·33·44에서 짝지어 검증했다.

Standard·seed 44에서 `mixed_512`는 채팅 최장 공백을 532.79 ms에서 35.69 ms로 줄였다. 공백은 예상보다 짧았지만, 채팅 p99 ITL은 두 부하의 세 seed 모두에서 사전에 정한 20 ms를 넘겼고 문서 평균 TTFT도 늘었다. Baseline도 최장 공백 한도를 넘겨 두 설정 모두 배포를 보류했다. 새 clone에서 다시 실행했을 때도 한도 판정은 같았다.



## 1. 문제와 목표



채팅 16개가 스트리밍 중일 때 16,000토큰짜리 문서 요청이 들어오면 채팅 출력이 얼마나 끊기는지 확인했다. 채팅은 요청당 입력 256토큰, 출력 512토큰으로 고정했다. Standard에서는 문서 1개, stress에서는 문서 2개를 보냈으며 문서당 출력은 8토큰이다.



채팅 p99 ITL과 최장 출력 공백을 먼저 확인하고, 두 지표가 한도 안에 든 설정에서 문서 평균 TTFT를 비교하는 것이 목표다. p99 ITL은 토큰 사이 간격의 추정치이고, 최장 출력 공백은 실제로 출력 청크가 도착한 시각 사이의 최댓값이다.



## 2. 가설과 근거



4차시 16K 실험에서 관측한 10.68초 공백을 처음에는 연속 prefill에 따른 지연으로 해석했다. 멘토님 피드백을 받고 로그를 다시 보니 지연이 첫 prefill 청크에 집중됐고, mixed를 켰을 때의 102.48ms 공백은 문서 요청이 끝난 뒤에 발생했다. 두 수치는 이전 실험의 관측값으로 남겼다.



이번에는 문서 prefill 사이에 채팅 decode가 실행될 기회가 늘어나면 최장 공백이 줄어들 것으로 예상했다. 자기 후보 `mixed_512`는 제공 설정 `mixed_chunk`에서 prefill 청크를 1,024토큰에서 512토큰으로 줄였다. 청크를 더 잘게 나누면서 문서의 첫 토큰은 늦어질 수 있다고 봤다.



## 3. 환경과 실험 순서



RTX 4090에서 Qwen3-1.7B와 SGLang을 사용했다. 세부 환경은 실행 기록을 참조한다. 로컬 mock과 GPU pilot으로 실행 경로를 확인한 뒤, seed 11로 baseline의 standard와 stress를 측정했다. 이후 채팅 p99 ITL은 20ms, 최장 공백은 200ms로 한도를 정하고 후보 비교 전에 커밋했다.



seed 11의 standard에서 세 설정을 탐색했다. 최종 실험에서는 baseline과 `mixed_512`를 standard·stress 각각 seed 22, 33, 44에서 짝지어 측정했다. 총 12개 실행이 유효했다.



## 4. 탐색 실험과 후보 선택

먼저 standard·seed 11에서 세 설정을 비교했다. Baseline과 `mixed_chunk`를 비교해 mixed chunk를 켰을 때의 변화를 보고, `mixed_chunk`와 `mixed_512`를 비교해 청크 크기를 1,024토큰에서 512토큰으로 줄였을 때의 변화를 확인했다.

| 설정 | 채팅 p99 ITL | 최장 공백 | 문서 평균 TTFT | 판정 |
|---|---:|---:|---:|---|
| baseline | 9.33 ms | 532.58 ms | 557.34 ms | 최장 공백 초과 |
| mixed_chunk | 51.62 ms | 63.13 ms | 734.22 ms | p99 ITL 초과 |
| mixed_512 | 31.05 ms | 35.29 ms | 800.02 ms | p99 ITL 초과 |

청크를 512토큰으로 줄이자 제공 설정보다 최장 공백이 짧아지고 p99 ITL도 낮아졌다. 다만 p99 ITL은 여전히 20 ms 한도를 넘었고, 문서 평균 TTFT는 734.22 ms에서 800.02 ms로 늘었다.

탐색은 standard에서 한 번만 진행했기 때문에, 이 패턴이 다른 입력이나 문서가 두 개 들어오는 상황에서도 이어지는지 확인하고 싶었다. 그래서 `mixed_512`를 후속 검증 후보로 삼아 standard·stress 각각에서 seed 22·33·44로 baseline과 짝지어 비교했다.



## 5. 입력 조건과 출력 일치 여부

같은 profile·seed의 입력 해시는 6/6쌍이 일치했다. 저장된 출력 텍스트로 해시를 다시 계산한 결과 210/210건이 기록된 출력 해시와 일치했다.



같은 profile과 seed의 실행을 짝지어 비교했다. 출력 불일치는 `mixed_512`에서 standard 12/51건(23.53%), stress 13/54건(24.07%)이었다.



Standard의 seed 44에서 요청 ID 3의 원본 출력을 비교했다. 두 출력은 238번째 문자까지 일치했다. 이후 baseline은 `int` 타입 변수에 대한 설명으로, `mixed_512`는 `std::vector` 사용에 대한 설명으로 이어졌다. 저장된 텍스트를 Qwen3-1.7B 토크나이저로 다시 토큰화했을 때 첫 차이는 110번째 토큰이었다.



## 6. 최종 반복 실험 결과

Standard·seed 44의 클라이언트 타임라인에서 baseline의 최장 공백은 채팅 ID 6에서 0.168초부터 0.701초까지 이어졌다(532.79 ms). 문서 요청은 0.129초에 도착했고 첫 출력은 0.693초에 수신돼, 두 구간은 대부분 겹쳤다. `mixed_512`의 최장 공백은 채팅 ID 9에서 0.931초부터 0.967초까지 이어졌다(35.69 ms). 이 공백은 문서 도착(0.173초)과 첫 출력 수신(0.973초) 사이에 있었다.


| Profile | Baseline 문서 평균 TTFT | mixed_512 문서 평균 TTFT | 차이 | 차이의 95% 구간 |
|---|---:|---:|---:|---:|
| standard | 560.15 ms | 800.70 ms | +240.56 ms | +231.55\~+249.56 ms |
| stress | 846.96 ms | 1,251.54 ms | +404.58 ms | +370.13\~+439.03 ms |

같은 실행의 [baseline 서버 로그 23–39줄](results/mixed-confirm/baseline-standard-s44.log#L23-L39)에는 1,024토큰 단위의 문서 prefill이 이어지고, 마지막 640토큰 prefill 직후 Decode batch가 기록됐다. [mixed_512 로그 27–30줄](results/mixed-confirm/mixed_512-standard-s44.log#L27-L30)에서는 채팅 요청 16개가 실행 중일 때 문서 prefill의 새 입력 토큰 수가 496으로 기록됐다. 클라이언트 타임라인에서 관측한 최장 출력 공백은 baseline 532.79 ms, mixed_512 35.69 ms였다.

Baseline은 두 profile의 모든 seed에서 최장 공백 200ms를 넘었다. `mixed_512`는 두 profile의 모든 seed에서 채팅 p99 ITL 20ms를 넘었다. 두 한도를 동시에 충족한 설정은 없었다.



## 7. 예측과 실측 비교



| 지표 | `mixed_512` 사전 예상 | Standard · seed 44 실측 | 해석 |
|---|---:|---:|---|
| 채팅 최장 출력 공백 | 100~200 ms | 35.69 ms | 예상보다 짧았고 200 ms 한도를 충족했다. |
| 채팅 p99 ITL | 10~20 ms | 31.22 ms | 사전에 정한 20 ms 한도를 11.22 ms 넘었다. |
| 문서 TTFT | 550~850 ms | 799.71 ms | 예상 범위에 들었고, 같은 seed의 baseline 563.23 ms보다 늦었다. |

Seed 44에서 최장 출력 공백은 baseline 532.79 ms에서 `mixed_512` 35.69 ms로 줄었다. 하지만 standard의 세 seed에서 `mixed_512`의 p99 ITL은 31.11~31.53 ms로 모두 20 ms 한도를 넘었다. 최장 출력 공백은 실제 수신 청크 사이의 최대 간격이고, p99 ITL은 청크 수신 시각에서 추정한 토큰 간격의 99번째 백분위수다. 이번 실험에서는 가장 긴 끊김이 짧아졌어도 p99 ITL 기준은 충족하지 못했다.



## 8. 배포 판단과 한계



이번에 비교한 두 설정은 사전에 정한 기준에서 배포를 보류한다. `mixed_512`의 채팅 최장 공백 개선은 확인했지만 p99 ITL이 두 부하에서 반복해서 한도를 넘었고, 문서 평균 TTFT도 늘어났다. 출력 불일치율은 텍스트 일치 여부를 나타내며, 응답 품질은 별도로 평가하지 않았다.



## 9. 재현 방법과 분석 자료

최종 제출 브랜치를 새로 clone한 뒤, 저장소 루트에서 아래 명령을 실행했다.

    bash submissions/final/cypark7/run.sh results/final/mixed-repro

유효 run 12개와 분석 CSV·그래프를 다시 생성했다. Standard와 stress 모두에서 baseline은 최장 공백 200 ms, `mixed_512`는 p99 ITL 20 ms 한도를 넘겨 본 실험과 같은 판정을 얻었다.

재현 실험에서 `mixed_512`의 문서 평균 TTFT는 baseline보다 standard에서 241.84 ms, stress에서 418.23 ms 늘었다. 출력 불일치 건수는 standard 11/51건, stress 15/54건이었다. 본 실험에서는 각각 12/51건, 13/54건이었다.

- 본 실험 · [실행 CSV](results/mixed-confirm/runs.csv) · [요약 CSV](results/mixed-confirm/summary.csv) · [그래프](results/mixed-confirm/summary.png)
- 재현 실험 · [실행 CSV](results/mixed-repro/runs.csv) · [요약 CSV](results/mixed-repro/summary.csv) · [그래프](results/mixed-repro/summary.png)

## 10. GPU 사용 기록

RunPod RTX 4090 1장 · 표시 단가 $0.89/시간 · 청구 시간 50분 · GPU 청구액 $0.748 (12월 22일 UTC, RunPod Cloud GPU 내역)