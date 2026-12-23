# 특강: SGLang HiSparse와 HiCache

## 0. 수업 개요

HiSparse는 DeepSeek Sparse Attention 계열 모델과 PD 분리 환경에서만 동작해서 4090과 Qwen3-1.7B로는 돌려 볼 수 없습니다. 대신 지금까지 배운 식(KV 크기, admission, step 시간)으로 "이 기술이 무엇을 아끼고 무엇을 대가로 내는가"를 계산해 봅니다.

- ★ = 꼭 다룰 부분, 📖 = 시간이 남으면 다룰 부분
- 순서는 HiCache → HiSparse입니다. HiSparse는 같은 팀이 HiCache의 계층형 메모리 아이디어를 sparse attention에 적용한 기능이라, HiCache를 먼저 보면 HiSparse가 "무엇이 새로운가"가 분명해집니다.

### 시간표

| 시간 | 내용 | 연결되는 회차 |
| --- | --- | --- |
| 0\~3분 | 복습: KV가 GPU 메모리를 압박하는 두 가지 방식 | S1 §4, S3 §5, S4 §2 |
| 3\~14분 | HiCache: 밀려난 캐시를 CPU 메모리와 저장소에 보관 | S3 radix tree, S6 §5.4 |
| 14\~26분 | HiSparse: 실행 중인 요청의 KV를 CPU로 내리고 필요한 것만 올림 | S1 §5, S4 admission, S5 CUDA graph |
| 26\~30분 | 두 기능 비교, 우리 workload에 적용한다면, 질문 | 최종 프로젝트 workload |

- ★ 부분과 손 추적 예제만 진행하면 약 30분입니다. 코드로 보기(§2.5, §3.6)와 📖 표시 부분까지 다루면 40분 안팎이라, 시간에 맞게 골라서 쓰면 됩니다.
- 코드 발췌는 이 스터디와 같은 **SGLang v0.5.23** 기준이고 간추린 것입니다. 원문에는 SWA, Mamba, PD 분리, speculative decoding 분기가 섞여 있습니다.

### 수업 목표

1. HiCache와 HiSparse가 각각 **어떤 자원**을 아끼는지 구분한다. HiCache는 다시 계산하는 **연산**을, HiSparse는 실행 중 요청이 차지하는 **GPU 용량**을 아낀다.
2. KV 크기 식과 PCIe 대역폭으로 두 기능의 이득과 비용을 손으로 계산한다.
3. Session 6 §5.6의 "새 기술을 읽는 질문"을 실제 기능 두 개에 적용해 본다.

## 1. ★ 복습: KV가 GPU 메모리를 누르는 두 가지 방식 (3분)

### 1.1 우리 숫자

```text
Qwen3-1.7B KV 한 token = 2(K,V) × 28 layer × 8 KV head × 128 dim × 2 byte = 112 KiB
4090 KV pool ≈ 121k token ≈ 13 GiB

요청 하나의 KV
  입력 2,048 token          → 224 MiB
  문맥 32,768 token(32k)   → 3.5 GiB   → pool에 3개밖에 안 들어감
```

### 1.2 압박의 두 종류

|  | (가) 캐시가 밀려남 | (나) 실행 중 KV가 pool을 채움 |
| --- | --- | --- |
| 무엇이 GPU에 있나 | 이미 끝난 요청이 남긴 prefix KV (lock 0, evictable) | 지금 decode 중인 요청의 KV 전체 (lock > 0, protected) |
| 모자라면 | LRU leaf부터 지워짐 → 다음에 같은 prefix가 오면 **다시 prefill** | 새 요청을 못 받음 → **batch가 작아짐** → 처리량이 묶임 |
| 손해 보는 것 | 연산(TTFT) | 동시성(처리량) |
| 배운 곳 | S3 §5 eviction | S4 §2 admission, S1 §5.4 batching |
| 해결하는 기능 | **HiCache** | **HiSparse** |

- 둘 다 “GPU 메모리가 작다”는 같은 문제처럼 보이지만, 어떤 KV가 메모리를 차지하느냐가 다릅니다. 이 구분이 오늘 수업의 뼈대입니다.
- 공통 아이디어: GPU HBM은 24 GB인데 서버 CPU 메모리는 수백 GB\~수 TB입니다. 이 큰 메모리를 KV 창고로 쓰자는 것입니다.

### 1.3 생각해 볼 질문

> 최종 프로젝트 prefix workload의 stress(공유 prefix 그룹 24개가 차례로 도는 트래픽)에서는 cache hit이 0%까지 떨어질 수 있습니다. 이건 (가)와 (나) 중 어느 쪽 문제였을까요?

- 답: (가)입니다. 그룹 24개가 차례로 돌아서 같은 prefix가 다시 오기 전에 LRU가 지워 버렸습니다. 다만 실행 중 요청 11개가 pool을 거의 다 써서 캐시가 남을 자리 자체가 없었다는 점에서 (나)도 섞여 있습니다. HiCache를 보고 나서 이 질문으로 다시 돌아옵니다(§4).

## 2. ★ HiCache: 밀려난 캐시를 버리지 말고 내려 둔다 (11분)

### 2.1 한 줄 정의

RadixAttention 캐시를 GPU(L1) → 호스트 메모리(L2) → 저장소(L3)의 3단 계층으로 늘린 것입니다. CPU의 L1/L2/L3 캐시 구조에서 이름을 따왔습니다. 켜는 flag는 `--enable-hierarchical-cache`입니다.

*Diagram: GPU에서 밀려난 KV는 지워지지 않고 한 층 아래로 내려간다 (HiCache 3계층 · 내려보내기와 올리기)*

+ L1 · GPU HBM
  + RadixAttention 캐시 + 실행 중인 요청의 KV
  + 인스턴스 전용 · 4090은 24 GB
+ L2 · 호스트 DRAM
  + HiRadixTree가 정확한 주소까지 기록
  + 인스턴스 전용 · 수백 GB
+ L3 · 저장소 (file, Mooncake, 3FS, NIXL)
  + 메타데이터는 저장하지 않고 필요할 때 조회
  + 공유 backend면 인스턴스끼리 공유 가능
+ L1 · GPU HBM → L2 · 호스트 DRAM: 내려보내기 (write policy)
+ L2 · 호스트 DRAM → L1 · GPU HBM: 올리기: layer별로 계산과 겹침
+ L2 · 호스트 DRAM → L3 · 저장소 (file, Mooncake, 3FS, NIXL): L3에 없는 것만 기록
+ L3 · 저장소 (file, Mooncake, 3FS, NIXL) → L2 · 호스트 DRAM: prefetch (기본 256 token 이상 hit)

L1과 L2는 인스턴스 전용이고, 여러 서버가 같이 쓸 수 있는 건 공유 backend를 쓰는 L3뿐입니다.

### 2.2 HiRadixTree: S3의 radix tree에 주소록을 붙인 것

- S3에서 radix tree 노드 하나는 연속된 token 구간의 KV였습니다. HiRadixTree는 노드마다 그 KV가 **어디에 있는지**(GPU, CPU, L3, 또는 여러 곳)를 같이 기록합니다.
- L1·L2는 정확한 주소까지 기록하고, L3는 기록하지 않고 필요할 때 저장소에 물어봅니다. 수많은 서버가 쓰는 저장소의 상태를 계속 동기화하는 비용을 피하려는 설계입니다.
- S3의 eviction은 슬롯을 반납하고 노드를 지우는 것이었습니다. HiCache에서는 L1에서 지워도 L2에 사본이 있으면 노드가 살아 있어서, 다음 match에서 “L2 hit”이 됩니다.

### 2.3 요청 하나가 들어왔을 때: 세 단계

1. **local match**: 트리를 따라가며 L1, L2에서 맞는 길이를 셉니다. 데이터 복사가 없어서 빠릅니다. `page_size > 1`이면 page 단위로 맞춥니다.
2. **L3 prefetch**: 로컬에 없는 나머지를 L3에 조회합니다. hit이 임계값(기본 256 token)을 넘으면 L2로 미리 당겨 옵니다.
3. **GPU로 올리기와 기록**: prefill 중 layer N을 계산하는 동안 layer N+1의 KV를 올려서 전송 시간을 계산 뒤에 숨깁니다. prefill이 끝나면 새 KV를 정책에 따라 L2·L3에 기록합니다.

### 2.4 ★ 손 추적: 멀티턴 대화 하나 (칠판에서)

가정: system prompt 2,000 token + 질문 Q1 100 token, 답 100 token. 쓰기 정책은 `write_through`, page\_size 1.

```text
t=0  turn 1 도착   match: GPU hit 0, host hit 0 → 2,100 token 전부 prefill
                   끝나면 tree에 insert, write_through라 host(L2)에도 곧바로 복사
                   노드 [SYS+Q1+답 2,200]   GPU ○  host ○

t=1  다른 요청이 몰림  GPU가 모자라 LRU leaf를 evict
                   S3라면 노드를 지운다. HiCache는 host 사본이 있으니 GPU 슬롯만 반납
                   노드 [SYS+Q1+답 2,200]   GPU ×  host ○

t=2  turn 2 도착   match: GPU hit 0, host hit 2,200 → load_back
                   2,200 token을 layer별로 GPU에 올리면서 새 질문 Q2만 prefill
                   노드                     GPU ○  host ○
```

- S3에서였다면 t=2에 2,200 token을 처음부터 다시 prefill했을 것입니다. HiCache는 그걸 PCIe 복사로 바꿉니다.
- **노드의 네 가지 상태**: GPU○host○ / GPU○host×(아직 백업 전) / GPU×host○(GPU에서만 밀려남) / 둘 다×(삭제). host도 가득 차면 host에서도 LRU로 지웁니다(`evict_host`).
- 쓰기 정책을 바꾸면 이 그림이 어떻게 달라질까요?
  - `write_back`: t=0에는 복사하지 않고 **t=1에 evict하는 순간** host로 복사합니다. PCIe 쓰기는 줄지만 eviction이 복사를 기다려야 해서 메모리가 늦게 풀립니다.
  - `write_through_selective`: 노드의 hit 횟수가 임계값을 넘을 때만 복사합니다. 한 번 쓰고 끝나는 요청의 KV로 PCIe를 낭비하지 않는 대신, 처음 한두 번 재사용은 놓칠 수 있습니다.

### 2.5 코드로 보기 (📖, v0.5.23 간추림)

**GPU ↔ host 복사를 맡는 controller**

```python
# managers/cache_controller.py: HiCacheController  (간추림)
def write(self, device_indices, node_id):            # GPU → host 백업
    host_indices = self.mem_pool_host.alloc(len(device_indices))
    if host_indices is None:                         # host도 꽉 참 → 이번 백업은 포기
        return None
    self.write_queue.append(CacheOperation(host_indices, device_indices, node_id))
    self.start_writing()                             # 별도 CUDA stream에서 비동기로 복사
    return host_indices

def load(self, host_indices, node_id):               # host → GPU
    device_indices = self.mem_pool_device_allocator.alloc(len(host_indices))
    if device_indices is None:                       # GPU 슬롯이 없으면 못 올림
        return None
    self.load_queue.append(CacheOperation(host_indices, device_indices, node_id))
    return device_indices                            # 실제 복사는 start_loading()이 layer 단위로
```

- `load`도 **GPU 슬롯을 alloc**합니다. HiCache가 GPU 용량을 늘려 주지 않는다는 §2.8의 코드 근거입니다.

**layer별로 겹치기: 기다리는 쪽**

```python
# mem_cache/memory_pool.py: MHATokenToKVPool.get_key_buffer  (거의 원문)
def get_key_buffer(self, layer_id):
    # attention backend가 이 layer의 KV를 읽기 직전에 부른다
    if self.layer_transfer_counter is not None:
        self.layer_transfer_counter.wait_until(layer_id - self.start_layer)  # 이 layer의 전송만 기다림
    return self._get_key_buffer(layer_id)
```

- 복사하는 쪽은 layer 하나를 다 옮길 때마다 CUDA event를 남깁니다. 계산하는 쪽은 layer N의 event만 기다립니다. 그래서 layer N 계산과 layer N+1 전송이 겹칩니다.
- S4 §5의 overlap 스케줄링(CPU 일과 GPU 일을 겹치기)과 같은 발상을 **layer 단위**로 적용한 것입니다.

**언제 올리고, 언제 그냥 다시 계산하나**

```python
# mem_cache/unified_radix_cache.py: init_load_back → load_back  (크게 간추림)
if params.host_hit_length > 0:                       # match 결과 host에만 있는 부분이 있으면
    self.load_back(node, mem_quota)

# load_back 안
if kv_tokens < self.load_back_threshold:             # 기본 10 token. 너무 짧으면 그냥 다시 계산
    return False
if kv_tokens + 추가로_필요한_양 > mem_quota:           # S4 PrefillAdder의 남은 예산을 넘으면 포기
    return False
```

- host hit도 **S4 admission 예산 안에서만** 살아납니다. GPU가 꽉 찬 순간에는 host에 있어도 못 씁니다.

**L3의 key: prefix를 hash 사슬로**

- L3에는 page 단위로 저장하고, key는 그 page token들의 hash에 **앞 page의 hash를 이어 붙여** 만듭니다(`mem_cache/utils.py: get_hash_str(token_ids, prior_hash)`).
- 그래서 같은 prefix면 어느 서버에서 만들었든 같은 key가 되고, 앞부분이 하나라도 다르면 다른 key가 됩니다. radix tree의 "경로 = prefix"라는 성질을 hash 사슬로 옮긴 것이고, 인스턴스끼리 L3를 공유할 수 있는 이유입니다.
- 저장소 쪽 인터페이스(`mem_cache/hicache_storage.py: HiCacheStorage`)는 `batch_exists`, `batch_get`, `batch_set` 정도로 단순합니다. 새 저장소를 붙이기 쉬운 이유입니다.

### 2.6 다이얼들 (📖)

| flag | 선택지 | 의미 |
| --- | --- | --- |
| `--hicache-ratio` / `--hicache-size` | 배수 / GB | host pool 크기. ratio는 device pool의 몇 배인지(1보다 크게 권장), size는 rank당 GB로 지정 |
| `--hicache-write-policy` | `write_through`, `write_through_selective`, `write_back` | 바로 아래로 복사 / 여러 번 쓰인 hot 데이터만 복사 / 지워질 때만 복사 |
| `--hicache-storage-prefetch-policy` | `best_effort`, `wait_complete`, `timeout` | GPU가 준비되면 바로 중단 / 끝까지 기다림 / 시간 제한(기본 1초 + 1,024 token당 0.25초). 운영에는 timeout 권장 |
| `--hicache-mem-layout` | `layer_first`, `page_first`, `page_first_direct` | host에서 KV를 layer 순서로 둘지 page 단위로 붙여 둘지. page 단위가 L3 전송에 유리 |
| `--hicache-io-backend` | `direct`, `kernel` | 일반 CUDA 복사 / GPU 커널로 복사(권장, 최대 3배 빠름) |
| `--hicache-storage-backend` | `file`, `fast_file`, `mooncake`, `hf3fs`, `nixl`, `aibrix`, `dynamic` | L3 저장소 종류 |

- S3의 `--page-size`가 여기서 다시 중요해집니다. page가 크면 메타데이터가 줄고 전송이 커져서 I/O에 유리하지만, 부분 일치에서 hit을 잃습니다.

### 2.7 ★ 산수: 가져오기 vs 다시 계산 (칠판에서)

```text
prefix 트랙의 공유 prefix 1,536 token
  KV = 1,536 × 112 KiB = 168 MiB
  L2 → L1 (PCIe 4.0 x16, 실효 약 25 GB/s 가정)        ≈ 7 ms
  다시 prefill (4090 약 37k tok/s, 16K 문서 prefill 앞쪽 chunk 실측) ≈ 42 ms
  → 약 6배 빠름. layer별로 겹치면 7 ms 중 일부는 계산 뒤로 숨음
```

- S6 §5.4의 결론 그대로입니다. prefix가 길수록, 모델이 클수록 가져오는 쪽이 더 유리합니다.
- 📖 왜 모델이 클수록 유리한가: token 하나의 prefill 연산은 파라미터 수에 비례(약 2 × 파라미터 FLOP)하는데, KV 크기는 GQA나 MLA 덕분에 훨씬 천천히 늘어납니다. 70B급 GQA 모델은 연산이 1.7B의 약 40배인데 KV는 약 3배입니다(80 layer, KV head 8 가정 시 token당 320 KiB).
- 대가: host 메모리, PCIe 대역폭(다른 전송과 경쟁), 쓰기 정책에 따른 I/O 양.

### 2.8 ★ HiCache가 못 하는 것

L2에서 가져온 KV도 attention을 하려면 결국 **L1에 올라와 있어야** 합니다. 그래서 실행 중인 batch가 차지하는 GPU 용량은 그대로입니다. §1.2 표의 (가)는 풀지만 (나)는 못 풉니다. 이 빈칸을 채우는 것이 HiSparse입니다.

### 2.9 공개된 효과

- Novita AI: 코딩 에이전트(Qwen3-Coder-480B, 25K token 넘는 세션)에 3FS를 붙여 평균 TTFT 56% 감소, 처리량 2배, hit 40% → 80%.
- Ant Group: DeepSeek-R1-671B PD 분리 환경에서 Mooncake를 붙여, 재계산 대비 TTFT 84% 감소.
- LMSYS 벤치마크 전체로는 처리량 최대 6배, TTFT 최대 80% 감소.
- 공통점: 멀티턴 대화, 긴 문맥 QA, 코딩 에이전트처럼 **같은 prefix가 GPU 캐시 수명보다 긴 간격을 두고 돌아오는** 워크로드입니다.

## 3. ★ HiSparse: 실행 중인 요청의 KV를 CPU로 내리고 필요한 것만 올린다 (12분)

### 3.1 배경: sparse attention은 연산은 줄였지만 메모리는 안 줄었다

- DeepSeek Sparse Attention(DSA) 같은 모델은 decode step마다 indexer가 문맥 전체에서 top-k(예: 2,048) 위치만 골라 attention합니다. 문맥이 128k여도 attention이 읽고 계산하는 건 2,048 token뿐입니다.
- 문제는 어느 위치가 뽑힐지 미리 모른다는 것입니다. 그래서 전체 KV를 HBM에 그대로 둡니다. 메모리는 여전히 문맥 길이에 비례하고, batch는 여전히 용량에 묶입니다(§1.2의 (나)). 동시성을 올려도 처리량이 일찍 평평해집니다.
- 한 문장으로: **연산은 top-k만큼만 하는데 메모리는 문맥 전체만큼 잡고 있다.** 이 어긋남이 HiSparse의 출발점입니다.

### 3.2 아이디어

요청의 전체 KV는 host의 pinned 메모리에 두고, GPU에는 요청마다 고정 크기의 hot buffer만 둡니다. 매 step top-k 중 buffer에 없는 것만 가져옵니다.

*Diagram: GPU에는 요청마다 고정 크기 buffer만, 전체 KV는 host에 (HiSparse decode step · 4단계와 두 개의 저장소)*

+ decode step마다, layer마다 ①→④를 반복
+ ① top-k 선택 · indexer가 이번 step에 · 볼 위치 2,048개를 고름
+ ② swap-in · buffer에 있으면 hit · 없으면 LRU 자리에 복사
+ ③ attention · device buffer만 읽음 · 계산량은 top-k로 고정
+ ④ 백업 · 새 token의 KV를 · host에 비동기로 기록
+ GPU · 요청별 device buffer (고정 크기)
  + device\_buffer\_size 슬롯, 기본 top\_k의 2배
  + 이번 step의 top-k가 여기 모임 · LRU로 교체
  + 요청 하나의 GPU 사용량이 문맥 길이와 무관
+ Host · pinned 메모리
  + 요청의 전체 KV (문맥 전체)
  + 크기 = device pool × host\_to\_device\_ratio
  + PD 분리: prefill KV가 RDMA로 여기 바로 기록
+ ① top-k 선택 → ② swap-in
+ ② swap-in → ③ attention
+ ③ attention → ④ 백업
+ ③ attention → GPU · 요청별 device buffer (고정 크기): 읽기 (③)
+ Host · pinned 메모리 → GPU · 요청별 device buffer (고정 크기): miss만 host에서 복사 (②)
+ ④ 백업 → Host · pinned 메모리: 새 KV 백업 (④)

- HiCache는 끝난 요청의 prefix를 내렸지만, HiSparse는 **지금 decode 중인 요청**의 KV를 내립니다. 그래서 S4 admission의 한도가 "요청 전체 KV"에서 “buffer 크기”로 바뀝니다.
- KV의 위치만 바뀌고 계산은 같아서 **출력이 바뀌지 않습니다**. 우리 최종 프로젝트의 lossless 조건에 맞는 종류의 최적화입니다. 희소성 자체는 모델 설계에 이미 들어 있는 것입니다.

### 3.3 왜 될까: 연속된 step의 top-k는 많이 겹친다

- 다음 token을 만들 때 중요한 위치는 직전 step과 비슷합니다. 그래서 LRU buffer에 남아 있는 것이 다시 뽑히고, 새로 가져올 것은 일부뿐입니다.
- LMSYS 측정(DeepSeek-V3.2, top-k 2,048, LongBenchV2): buffer를 2,048에서 4,096으로 키우고 LRU를 쓰면 miss 수가 크게 줄었습니다.
- S3 eviction의 LRU와 같은 논리입니다. 다만 여기서는 요청 사이가 아니라 **요청 하나 안의 token 단위 캐시**입니다.
- layer끼리 선택을 공유하는 모델은 다음 layer 것을 미리 가져와서, 논문에 따르면 남은 miss 비용의 약 절반을 숨깁니다.

### 3.4 ★ 손 추적: buffer 6칸, top-k 4 (칠판에서)

가정: 요청 하나의 문맥 20 token(위치 0\~19)은 모두 host에 있고, GPU device buffer는 6칸, 매 step top-k 4개를 고릅니다. 이번 step에 뽑힌 것은 지울 수 없고, 자리가 없으면 가장 오래전에 쓴 것(LRU)을 내보냅니다.

| step | top-k | hit | miss → 동작 | buffer (슬롯 순서) |
| --- | --- | --- | --- | --- |
| 1 | 3, 7, 12, 18 | 없음 | 4개 모두 host에서 복사 | 3, 7, 12, 18, ·, · |
| 2 | 3, 7, 12, 19 | 3, 7, 12 | 19 → 빈칸에 복사 | 3, 7, 12, 18, 19, · |
| 3 | 3, 9, 12, 19 | 3, 12, 19 | 9 → 빈칸에 복사 | 3, 7, 12, 18, 19, 9 |
| 4 | 3, 7, 15, 19 | 3, 7, 19 | 15 → 빈칸 없음. 후보 12(step 3), 18(step 1), 9(step 3) 중 가장 오래된 18을 내보냄 | 3, 7, 12, 15, 19, 9 |

- 16번 고른 것 중 miss는 7번입니다. 처음 채우는 step 1을 빼면 step당 1개(25%)만 가져왔습니다.
- **문제: buffer를 top-k와 같은 4칸으로 줄이면?** step 2에 18, step 3에 7이 밀려납니다. step 4에는 7과 15가 둘 다 miss가 되어 총 8번입니다. buffer가 크면 **잠깐 안 쓰였다가 다시 뽑히는 것**(여기서는 7)을 살려 둡니다. LMSYS가 보여 준 2,048 → 4,096 비교가 이 효과입니다. 기본값이 top\_k의 2배인 이유도 여기에 있습니다.
- 반대로 buffer를 키우면 요청 하나가 GPU를 더 차지해서 동시에 돌릴 수 있는 요청 수가 줄어듭니다. `device_buffer_size`는 miss와 batch 크기를 맞바꾸는 다이얼입니다.
- 방금 만든 token의 KV는 별도의 예약 슬롯에 항상 있고, 다음 step에 host로 백업됩니다(그림의 ④).
- 실제로는 이 과정이 **요청 × layer마다** 따로 일어납니다. layer마다 top-k가 다를 수 있기 때문입니다.

### 3.5 구현에서 볼 것 (📖)

- ② swap-in은 CUDA 커널 하나입니다. hit 확인, LRU 교체, host→GPU 복사를 한 번에 하고 **decode CUDA graph 안에 들어갑니다**.
- S5 §4와 연결: graph는 녹화한 커널 순서를 그대로 재생하므로 CPU가 중간에 "이번에 뭘 복사할까"를 판단할 틈이 없습니다. 그래서 판단을 GPU 커널 안으로 옮긴 것입니다.
- 문맥이 buffer보다 짧은 요청은 전부 GPU에 들어가므로 빠른 경로를 탑니다.
- PD 분리에서 prefill 인스턴스는 HiSparse를 모릅니다. prefill이 만든 KV를 NIXL이나 Mooncake의 RDMA로 decode 인스턴스의 host pool에 바로 씁니다.

### 3.6 코드로 보기 (📖, v0.5.23 간추림)

**두 개의 allocator: 논리 주소와 실제 GPU 슬롯**

```python
# mem_cache/allocator/hisparse.py: HiSparseTokenToKVPoolAllocator  (간추림)
self._size_full     = size * host_to_device_ratio   # 논리 주소 공간: host까지 포함한 전체 KV 자리
self._size_hisparse = size                           # 실제 GPU device buffer 슬롯 수
self.logical_attn_allocator  = PagedAllocator(self._size_full, ...)
self.hisparse_attn_allocator = PagedAllocator(self._size_hisparse, ...)
self.full_to_hisparse_device_index_mapping = ...     # 논리 위치 → GPU 슬롯 번호 표

def available_size(self):
    return min(self.logical_attn_allocator.available_size(),
               self.hisparse_attn_allocator.available_size())
```

- 운영체제의 가상 메모리와 같은 구조입니다. 요청은 논리 주소(S3의 `req_to_token`에 들어가는 위치)만 보고, mapping 표가 그 위치가 지금 GPU 어느 슬롯에 있는지를 알려 줍니다.
- S4 admission이 보는 "남은 자리"는 두 allocator 중 작은 쪽입니다. 문맥 전체를 담을 논리 자리와 buffer를 담을 GPU 자리가 둘 다 있어야 들어올 수 있습니다.

**swap-in이 하는 일: 테스트용 참조 구현**

```python
# managers/hisparse_coordinator.py: naive_load_topk  (커널 검증용 참조 구현, 간추림)
for i in range(num_reqs):
    seq_len, selected = seq_lens[i], top_k_tokens[i]
    if seq_len <= self.device_buffer_size:            # 짧은 요청: 전부 GPU에 있음 → 빠른 경로
        device_indices = self.req_to_device_buffer[req, selected]
    else:
        latest = (selected == seq_len - 1)            # 방금 만든 token은 예약 슬롯에
        device_indices[latest] = self.req_to_device_buffer[req, self.device_buffer_size]
        host_locs   = self.req_to_host_pool[req, selected[~latest]]   # 나머지의 host 주소
        buffer_locs = self.req_to_device_buffer[req, :num_to_load]
        self.mem_pool_host.load_to_device_per_layer(..., host_locs, buffer_locs, layer_id)
```

- 이 참조 구현은 hit 검사 없이 매번 다 복사합니다. 실제 커널(`load_cache_to_device_buffer_mla`)은 여기에 §3.4의 hit 검사와 LRU 교체를 더해 miss만 복사하고, 파이썬 for문 대신 요청마다 GPU thread block을 하나씩 붙입니다(`swap_in_block_size`).
- "느리지만 확실히 맞는 버전"을 두고 빠른 커널의 결과를 비교하는 것은 커널 개발의 기본 패턴입니다.

**attention 직전의 연결점**

- `layers/attention/dsa_backend.py`에서 attention 직전에 `swap_in_selected_pages(...)`를 부릅니다. top-k로 고른 **논리 위치**가 **buffer 슬롯 번호**로 바뀌어 돌아오고, 이 표를 `flashmla_sparse` 커널에 넘깁니다.
- S5 §2.2에서 본, attention 커널에 “KV가 어디 있는지” 표를 넘기는 구조 그대로입니다. 커널은 그 슬롯이 원래 host에서 왔는지 모릅니다.

**무엇은 GPU에 남는가: indexer 캐시**

- DSA의 indexer는 top-k를 고르려면 **모든 token의 점수**를 매겨야 합니다. 그래서 indexer가 쓰는 작은 key 캐시는 내리지 않습니다. 코드에서도 HiSparse용 DSA pool은 indexer buffer를 `size × host_to_device_ratio`, 즉 논리 주소 전체 크기로 GPU에 잡습니다(`mem_cache/hisparse_memory_pool.py`).
- DeepSeek-V3.2 기준으로 attention KV는 token·layer당 576차원(MLA)이고 indexer key는 128차원(FP8)이라 훨씬 작습니다. 책에 비유하면 **색인은 가지고 다니고 본문은 서고에 둔다**는 설계입니다.

### 3.7 설정과 조건

`--enable-hisparse`로 켜고, `--hisparse-config`에 JSON을 넣습니다(예: top\_k 2048, device\_buffer\_size 6144, host\_to\_device\_ratio 10).

| 항목 | 기본값 | 의미 |
| --- | --- | --- |
| `top_k` | 2048 | 매 step 고르는 위치 수 |
| `device_buffer_size` | top\_k의 2배 | 요청마다 GPU에 두는 슬롯 수. 클수록 miss가 줄고 batch는 작아짐 |
| `host_to_device_ratio` | 2 | host pool이 device pool의 몇 배인지. host RAM 약 1 TB면 5, 약 2 TB면 10 정도 |
| `swap_in_block_size` | 960 | swap-in 커널의 thread block 크기 |

- **PD 분리의 decode 인스턴스에서만** 켭니다(현재 문서 기준).
- 모델: DSA 계열(DeepSeek-V3.2, GLM-5.1, GLM-5.3-Flash, Kimi-K3.1의 DSA layer), DeepSeek V4, MiniMax M3.
- CUDA BF16은 `flashmla_sparse` backend가 기본입니다. 실험적 기능입니다.
- 그래서 **4090 + Qwen3-1.7B로는 돌려 볼 수 없습니다**. Qwen3는 모든 token에 attention하는 dense 모델이고 top-k를 고르는 indexer가 없습니다.

### 3.8 ★ 산수: 얼마나 더 넣고, 무엇을 내는가 (칠판에서)

Qwen3 숫자를 빌린 사고실험입니다. 실제 모델에는 적용되지 않지만 구조를 이해하기에는 충분합니다.

```text
가정: 문맥 32k 요청, KV 112 KiB/token, 4090 pool 121k token

전부 GPU에:  요청당 32,768 token → pool에 3개
HiSparse식:   요청당 buffer 4,096 token(top_k 2,048 × 2) → 121k ÷ 4,096 ≈ 29개 (약 10배)
대신 host:   29 × 3.5 GiB ≈ 102 GiB

step당 추가 I/O = 요청 수 × miss token 수 × 112 KiB
  요청당 miss 100 token이면 29 × 100 × 112 KiB ≈ 317 MiB
  PCIe 실효 25 GB/s로 ≈ 13 ms → decode step 하나(10 ms 안팎)보다 길다
```

- 이득은 **batch 증가**(S1 §5.4: decode는 batch를 키울수록 처리량이 거의 공짜로 늘어남), 비용은 **miss I/O**입니다. S5 §3의 step 시간 식에 ‘host→GPU 전송’이라는 항이 새로 붙는 셈입니다.
- 그래서 두 가지가 나옵니다. miss가 적어야만 이득이고(§3.3의 지역성이 핵심), 동시성이 낮으면 batch 이득은 작고 I/O만 남아 손해입니다. CPU–GPU 대역폭이 큰 Grace Blackwell 같은 플랫폼에서 더 유리하다는 것도 같은 식에서 나옵니다.

### 3.9 공개된 효과

- GLM-5.1-FP8, 입력 32k / 출력 8k, 8×H200(PD colocated): 동시성을 올릴수록 거의 선형으로 늘어 동시성 256에서 baseline의 3배 이상. 동시성이 낮을 때는 약간 손해.
- 2×H20 PD 분리, 긴 문맥: 최대 5배.
- 논문(H200, B200, GH200, DSA·NSA·Quest 세 계열): 최대 생성 처리량 4.7배, token당 지연은 비슷, 부하가 높을 때 TTFT 감소.
- 숫자가 실험마다 다른 건 하드웨어, 모델, 문맥 길이, 배포 방식이 다르기 때문입니다. S6에서 배운 대로 "몇 배"는 조건과 함께 읽어야 합니다.

## 4. ★ 두 기능 비교와 우리 workload에 적용한다면 (4분)

### 4.1 한 표로

|  | HiCache | HiSparse |
| --- | --- | --- |
| CPU로 내리는 KV | 끝난 요청이 남긴 prefix (evictable) | 지금 decode 중인 요청의 KV (protected) |
| 아끼는 것 | 다시 하는 prefill 연산 → TTFT | 실행 중 요청의 GPU 용량 → batch, 처리량 |
| 주로 작동하는 단계 | prefill 전 (match, prefetch, load) | decode 매 step |
| GPU에 올라와야 하는 것 | 가져온 prefix 전체 | 이번 step의 top-k뿐 |
| 대가 | host 메모리, PCIe 대역폭, 쓰기 I/O | host 메모리, step마다 miss I/O |
| 대상 모델 | 거의 모든 모델 | sparse attention 모델(DSA 등)만 |
| 효과가 큰 곳 | 멀티턴, 코딩 에이전트, 긴 문맥 QA | 긴 문맥 + 높은 동시성 |
| 손해인 곳 | 재사용이 없는 트래픽 | 낮은 동시성, 짧은 문맥 |
| 우리 4090 + Qwen3 | 켜 볼 수는 있음(최종 프로젝트 허용 목록에는 없음) | 불가 |

- 두 기능의 공통 구조: 빠르고 작은 메모리(HBM) + 느리고 큰 메모리(DRAM) + 둘 사이를 오가는 LRU 캐시. 운영체제의 가상 메모리와 같은 모양입니다. 두 번 나오는 단어가 둘 다 ‘page table’(S3의 req\_to\_token, HiRadixTree, HiSparse의 buffer 표)인 것도 그 때문입니다.

### 4.2 S6 §5.6 질문으로 읽기

| 질문 | HiCache | HiSparse |
| --- | --- | --- |
| batch는 어떻게 만드는가 | 그대로 | admission의 한도가 전체 KV에서 buffer 크기로 바뀜 |
| KV는 어떻게 관리하는가 | radix tree에 위치(GPU/CPU/L3)를 추가 | 요청별 buffer와 host 전체 사본 |
| 이전 계산은 어떻게 재사용하는가 | GPU 캐시 수명을 넘어서 재사용 | (재사용이 목적이 아님) |
| step 시간 식의 어느 항을 줄이나 | prefill 연산 항 | 직접 줄이지 않음. batch를 키워 step당 출력을 늘리고 전송 항을 추가 |
| 어떻게 재나 | hit 비율(L1/L2/L3별), TTFT | 동시성별 처리량 곡선, miss 수, ITL |

### 4.3 생각해 볼 질문 (최종 프로젝트 workload로)

**Q1. (prefix) stress에 HiCache를 켜면 무엇이 바뀌고 무엇이 그대로일까요?**

- prefix 24개 = 36,864 token ≈ 3.9 GiB입니다. `--hicache-ratio 2`면 host pool이 49,152 token이라 전부 들어갑니다.
- 바뀌는 것: L1에서 LRU가 지운 prefix가 L2에서 hit → prefill 1,536 token을 약 42 ms 대신 약 7 ms의 로드로 대신 → TTFT 감소 예상.
- 그대로인 것: 가져온 prefix도 L1에 올라와야 하니 실행 중 11개가 pool을 채우는 구조는 같고, 첫 묶음의 대기도 같습니다.
- 주의: 계산상 예측이고 측정하지 않았습니다.

**Q2. (batch) 입력 512, 출력 128인 batch 트랙에 HiSparse가 있다면 도움이 될까요?**

- 안 됩니다. 요청 하나가 640 token(약 70 MiB)이라 buffer보다 짧아서 전부 GPU에 들어가고, 32개를 돌려도 KV가 pool의 1/6밖에 안 됩니다. 이 트랙의 병목은 용량이 아니라 꼬리와 스케줄입니다.

**Q3. (mixed) 16K 문서에는 둘 중 무엇이 쓸모 있을까요?**

- HiCache는 **같은 문서가 다시 올 때만** 쓸모가 있습니다. 그러면 16K prefill(약 0.5초)이 로드(16,000 × 112 KiB ≈ 1.7 GiB, 약 70 ms)로 바뀌고, 채팅을 멈추게 하던 공백 자체가 크게 줄어듭니다. 매번 새 문서라면 효과가 없습니다.
- HiSparse는 모델이 지원하지 않고, 이 트랙의 문제는 decode 용량이 아니라 prefill과 decode의 간섭입니다.

## 5. 정리, 예상 질문, 참고 자료

### 5.1 오늘의 요약 (마지막 1분)

1. GPU 메모리를 누르는 KV는 두 종류다. 끝난 요청의 캐시(밀려나면 다시 계산)와 실행 중 요청의 KV(많으면 batch가 작아짐).
2. HiCache는 앞의 것을 CPU 메모리와 저장소로 내려 두어 **연산**을 아낀다. 가져오는 비용이 다시 계산하는 비용보다 싸다는 산수가 근거다.
3. HiSparse는 뒤의 것을 CPU로 내리고 top-k만 올려 **GPU 용량**을 아낀다. sparse attention 모델에서만 되고, 연속 step의 top-k가 겹친다는 지역성이 근거다.
4. 둘 다 이득은 무엇을 아끼느냐에, 비용은 PCIe를 오가는 바이트에 있다. 새 기능을 만나면 이 두 숫자부터 계산하자.

### 5.2 예상 질문과 답

**CPU 메모리로 옮기면 오히려 느려지지 않나요?**

- 옮기는 양이 다시 계산하는 시간보다 싸면 빨라지고, 아니면 느려집니다. HiCache는 긴 prefix에서 대체로 이기고(§2.7), HiSparse는 miss가 적고 동시성이 높을 때만 이깁니다(§3.8). 그래서 HiSparse는 낮은 동시성에서 약간 손해라고 공식적으로 밝히고 있습니다.

**HiSparse를 쓰면 답이 달라지나요?**

- KV의 위치만 바뀌고 계산은 같아서 같은 sparse 모델 기준으로 출력이 바뀌지 않습니다. top-k만 보는 것 자체는 모델이 원래 그렇게 학습된 구조입니다. dense 모델을 억지로 top-k만 보게 하는 기법과는 다릅니다.

**왜 PD 분리에서만 되나요?**

- 현재 SGLang 문서 기준으로 decode 인스턴스 전용입니다. prefill이 KV를 RDMA로 decode의 host pool에 바로 쓰는 구조라 prefill 쪽은 HiSparse를 몰라도 됩니다. LMSYS 블로그에는 colocated 실험도 있지만 지금 문서의 지원 조건은 PD 분리입니다.

**HiCache와 HiSparse를 같이 쓸 수 있나요?**

- 문서에 조합 예시는 없습니다. HiSparse decode 예시는 radix cache를 끄고 있고, 모델별 주의사항에도 decode 쪽 radix cache 옵션과 함께 쓸 수 없다는 내용이 있습니다. 지금은 '역할이 다른 두 기능'으로 이해하면 됩니다.

**우리 4090에서 HiCache를 해 볼 수 있나요?**

- 서버에 `--enable-hierarchical-cache --hicache-ratio 2`를 붙이면 켤 수는 있습니다. 최종 프로젝트 runner의 허용 목록에는 없어서 본 실험에는 쓸 수 없고, 이 조합으로 강사가 직접 검증하지도 않았습니다. 해 본다면 prefix stress처럼 GPU 캐시에서 밀려나는 워크로드에서 hit 비율과 TTFT를 비교하는 게 좋은 부록 실험이 됩니다.

**다른 엔진에도 있나요?**

- vLLM 문서와 블로그에도 HiSparse 이름의 설계와 GLM 계열에 적용한 오프로딩 사례가 있습니다. 같은 아이디어가 엔진을 넘어 퍼지고 있다는 정도로 언급하면 됩니다.

### 5.3 복습 퀴즈

1. HiCache를 켜면 동시에 돌릴 수 있는 요청 수가 늘어날까요?
   - 답: 아니요. host에서 올리는 `load`도 GPU 슬롯을 alloc합니다. 줄어드는 것은 다시 하는 prefill 연산이고, 그 결과 TTFT가 줄고 GPU 시간이 남아 처리량이 오를 수는 있습니다.
2. eviction이 잦은 서버에서 "메모리를 빨리 돌려받는 것"이 중요하다면 write\_through와 write\_back 중 무엇이 유리할까요?
   - 답: write\_through. 미리 복사되어 있어서 evict 즉시 GPU 슬롯을 반납합니다. 대가는 한 번만 쓰고 끝날 KV까지 복사하는 PCIe 쓰기입니다.
3. 📖 L3 key에 앞 page의 hash를 이어 붙이는 이유는?
   - 답: KV는 앞 token에 따라 값이 달라지기 때문입니다. 같은 page 내용이라도 앞 prefix가 다르면 다른 KV이므로 다른 key여야 합니다. 반대로 같은 prefix는 어느 서버에서든 같은 key가 되어 공유됩니다.
4. HiSparse에서 `device_buffer_size`를 top\_k와 같게 두면 무엇이 좋아지고 무엇이 나빠질까요?
   - 답: 요청당 GPU 사용량이 줄어 batch는 커지지만, 직전 step에 안 뽑힌 것이 바로 밀려나 miss가 늘어납니다(§3.4의 4칸 계산).
5. HiSparse가 낮은 동시성에서 오히려 느린 이유를 step 시간 식으로 설명해 보세요.
   - 답: 동시성이 낮으면 원래도 GPU에 다 들어가서 batch 이득이 없습니다. 남는 건 step마다 더해지는 miss 전송 항뿐입니다.
6. Qwen3-1.7B 같은 dense 모델에 HiSparse를 붙이면 어떻게 될까요?
   - 답: 매 step 모든 token을 읽으니 buffer에 담을 '일부'가 없습니다. 문맥이 buffer보다 길면 매 step 전체 KV를 PCIe로 옮겨야 해서 훨씬 느려집니다. 그래서 지원 대상이 sparse attention 모델로 한정됩니다.
7. 📖 HiSparse에서도 indexer의 key 캐시는 GPU에 남기는 이유는?
   - 답: top-k를 고르려면 모든 token의 점수를 매겨야 해서 매 step 전부 읽습니다. 크기가 attention KV보다 훨씬 작아서 GPU에 두는 비용도 작습니다.

### 5.4 참고 자료

- [SGLang 문서: HiSparse Guide](https://docs.sglang.io/advanced_features/hisparse_guide.html)
- [LMSYS 블로그: SGLang HiSparse (2026-04-10)](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse)
- [논문: HiSparse, Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management](https://arxiv.org/abs/2608.07009)
- [SGLang 문서: HiCache System Design](https://docs.sglang.io/advanced_features/hicache_design.html)
- [LMSYS 블로그: SGLang HiCache (2025-09-10)](https://lmsys.org/blog/2025-09-10-sglang-hicache)
- 이 스터디: Session 1 §4\~5(KV 크기, batching), Session 3 §5(eviction), Session 4 §2(admission), Session 5 §3\~4(step 시간, CUDA graph), Session 6 §5.4·§5.6(HiCache 산수, 새 기술 읽는 질문)
