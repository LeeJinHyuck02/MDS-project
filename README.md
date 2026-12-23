# Where Did AlphaGo Change the Game?

**초인적 AI 이후 프로 바둑의 수 선택은 대국의 어느 단계에서, 얼마나 바뀌었나**

> **In short.** We compare 85,989 professional Go games before (2010–2015) and after (2018–2025) superhuman AI, move by move, using entropy, power laws, topological data analysis and era classification. The change is concentrated in the opening. A random forest tells the two eras apart from the board at move 10 with ROC-AUC 0.95, but only 0.56 at move 150. Move 4 became more standardised than in any comparable pair of periods since 1990, while local move patterns after move 30 changed by only about 1%. Figures and code comments are in English; the rest of this page is in Korean.

POSTECH 수학과 이진혁의 MTH 432 수리데이터사이언스 기말 프로젝트(2026년 12월)입니다. 분석 코드, 테스트, 결과 표와 그림을 담고 있습니다.

## 핵심 결과

AI 이후의 변화는 초반에 몰려 있고, 수가 진행될수록 작아집니다.

<p align="center">
  <img src="results/figures/fig_depth_profile.png" width="640" alt="수 번호에 따른 AI 전후 차이의 크기. 초반 수순의 분포 이동, 위약 대비 판별 AUC, 위상 구조 변화, 국소 패턴 엔트로피 변화">
</p>

| 대국 단계 | 측정한 것 | AI 이전 → 이후 |
| --- | --- | --- |
| 초반 | 백의 첫 수가 흑 첫 수의 대각 귀에 놓인 비율 | 22.8% → 53.5% |
| 초반 | 20수 안에 화점 밑 삼삼에 침입한 비율 | 25.7% → 51.4% |
| 4번째 수 | 앞의 세 수를 알 때 남는 선택의 폭(조건부 엔트로피) | 1.40 → 1.19 bits |
| 10수째 → 150수째 | 국면만 보고 시대를 맞히는 성능(랜덤 포레스트 ROC-AUC) | 10수째 0.952, 150수째 0.562 |
| 31수 이후 | 착점 주변 3×3 모양의 다양성(엔트로피) | 구간별로 0.5–1.2% 감소 |

- **초반 수법은 2018년에 급변했고, 2025년까지 유지됐습니다.** 대각 귀 배치와 이른 삼삼 침입은 2010–2017년에 큰 변화가 없다가 2018년부터 크게 늘었습니다.
- **4번째 수는 정형화됐습니다.** 감소 폭은 1990년 이후 AI와 무관한 시기 쌍 20개의 변화보다 모두 컸습니다.
- **초반 수순 전체는 더 다양해졌지만, AI 때문이라고 단정할 수 없습니다.** 처음 5수의 엔트로피는 7.53에서 8.06 bits로 늘었습니다. 그러나 3년씩 묶어 비교하면 AI와 무관한 시기 쌍에서도 이 정도 변화가 흔했습니다. 비교 구간을 6년과 8년으로 잡으면 깊이에 따라 결과가 갈립니다([표](results/tables/table_p1_placebo_test.csv)).
- **중반 이후의 차이는 작습니다.** AI 전후를 구별하는 AUC가 무관한 시기 쌍의 최댓값을 넘는 폭은 10수째 0.168에서 150수째 0.004로 줄었습니다(랜덤 포레스트, 2013–2015년 대 2018–2020년).

<p align="center">
  <img src="results/figures/fig_p1_signatures.png" width="820" alt="1990년부터 2025년까지 대각 귀 배치, 이른 삼삼 침입, 흑 첫 수 삼삼의 연도별 비율">
</p>

전체 수치는 [results/summary.json](results/summary.json)과 [results/tables/](results/tables/)에, 그림은 [results/figures/](results/figures/)에 있습니다.

## 데이터

- **출처:** A. E. Brouwer가 관리하는 [CWI 기보 모음](https://homepages.cwi.nl/~aeb/go/games/)(퍼블릭 도메인). 일본 기전이 중심이고 LG배, 삼성화재배 같은 국제 기전도 들어 있습니다.
- **정제:** 98,739국을 읽어 접바둑, 아마추어 대국, AI 대국, 중복, 불법수가 있는 대국 등을 빼고 85,989국을 남겼습니다. 단계별 제외 수는 [filter_log.csv](results/tables/filter_log.csv)에 있습니다.
- **시대 구분:** AI 이전은 2010–2015년, AI 이후는 2018–2025년입니다. AlphaGo 대국과 공개 AI의 보급이 있었던 2016–2017년은 주 비교에서 뺐습니다.

기보 원본은 저장소에 없으며, 실행하면 약 48 MB를 내려받습니다. 원본은 계속 갱신됩니다. `results/`의 결과는 2026년 12월 3일에 받은 파일(47,589,610바이트)로 만들었으므로, 지금 다시 실행하면 수치가 조금 달라집니다.

12월 23일 자료(정제 후 86,644국)로 전체를 다시 실행해 비교했습니다.

- 핵심 수치는 거의 같습니다. 4번째 수의 엔트로피 변화는 −0.218에서 −0.216 bits로, 150수째 AUC는 0.562에서 0.559로 바뀌었고, 10수째 AUC는 0.952로 같습니다.
- H1, H3, H4의 판정은 같습니다.
- **H2는 "엇갈림"에서 "지지되지 않음"으로 바뀌었습니다.** 사전 기준의 "지지"를 만든 81–150수 구간의 작은 효과가 새 자료에서는 95% 구간에 0을 포함합니다. 아래 표의 H2 판정은 이만큼 불안정합니다.

대국이 더 쌓여도 비교 구간이 바뀌지 않도록 AI 이후의 마지막 해를 [config.yaml](config.yaml)의 `post_end: 2025`로 고정했습니다. `auto`로 바꾸면 대국 수가 충분한 마지막 해까지 자동으로 넓어지지만, 2018–2025년을 전제로 한 `12_p1_placebo.py`는 오류로 멈춥니다.

## 방법

| 분석 | 측정 대상 | 대국 단계 | 스크립트 |
| --- | --- | --- | --- |
| P1 정보이론 | 초반 수순의 엔트로피, 시대 간 Jensen–Shannon 발산 | 1–5수(6수는 잠정) | `10`, `11` |
| P2 멱법칙 | 초반 수순의 쏠림(Zipf, Heaps), 3×3 국소 패턴의 분포 | 2–6수, 1–250수 | `20`, `21` |
| P3 위상 데이터 분석 | 영향력 지도의 지속성 호몰로지 | 10–150수 | `30`, `31` |
| P4 분류 | 국면으로 시대를 판별하는 성능 | 10–150수 | `40` |
| 위약 대조 | AI 경계가 없는 시기 쌍에 같은 분석을 적용한 기준선 | P1, P4와 같음 | `12`, `45` |

- 회전하거나 뒤집으면 같아지는 수순은 하나로 셉니다.
- 같은 해의 대국은 서로 독립이 아니므로 연도를 추론 단위로 삼고, 14개 연도의 시대 레이블을 바꾸는 3,003가지 경우를 모두 계산하는 정확 순열검정을 썼습니다.
- 유행은 AI가 없어도 해마다 변합니다. 위약 대조는 이런 통상적인 변화보다 AI 전후의 차이가 큰지를 확인합니다.

## 판정 기준과 사후 분석

가설별 판정 기준은 전체 데이터를 돌리기 전에 정했습니다. 외부 기관에 사전 등록한 것은 아니며, 공개하면서 커밋 기록을 새로 시작했기 때문에 이 저장소만으로는 기록 시점을 확인할 수 없습니다. 규칙은 [verdicts.py](src/goera/verdicts.py)에 구현되어 있습니다.

| 가설 | 미리 정한 "지지" 기준 | 사전 기준 판정 | 종합 판정 |
| --- | --- | --- | --- |
| **H1** 초반(1–5수)의 다양성이 줄었다 | 과반의 깊이에서 조건부 엔트로피가 유의하게 줄고, 유의하게 늘어난 깊이가 없음. 또는 과반의 깊이에서 2018–2020년에 늘었다가 이후 되돌아옴 | 엇갈림 | 엇갈림: 4번째 수는 감소, 2·3·5번째 수는 증가 |
| **H2** 깊은 수순은 다양해졌다 | 81수 이후 두 구간 중 하나 이상에서 3×3 패턴의 지수가 다양화 방향으로만 유의하고, 수렴한 구간이 없음 | 지지 | **엇갈림**: 다중 비교를 보정하면 유의하지 않고(p = 0.107), 보조 지표는 수렴 방향 |
| **H3** 100수째 국면의 위상 구조가 달라졌다 | 지속성 다이어그램의 에너지 검정이 유의하고, 시대 경계와 평활 폭을 바꿔도 유의함 | 기각 (p = 0.153) | **엇갈림**: Betti 곡선 4개 모두와 요약량 12개 중 4개가 유의하지만, 차이는 0.12 표준편차 이하 |
| **H4** 시대가 가장 잘 드러나는 단계가 있다 | 두 모델 모두 최고 AUC가 0.5보다 높고, 최저 AUC와 유의하게 다름 | 지지 | 지지: 두 모델 모두 10수째에서 최고 |

여기서 "유의"는 순열검정 p < 0.05이면서 95% 구간이 0을 포함하지 않는다는 뜻입니다(H3은 p값만, H4는 교차검증 보정 구간만 사용). H1과 H2는 시대 경계를 2016년이나 2017년으로 옮겨도 방향이 같아야 합니다.

H2와 H3의 종합 판정 규칙은 **결과를 본 뒤에** 추가했습니다. 사전 기준만으로는 근거가 약한 효과가 결론처럼 읽히거나 작지만 일관된 변화가 빠지기 때문입니다.

다음은 주요 결과를 본 뒤에 추가한 **사후 탐색적 분석**입니다.

- 대표 수법 지표(대각 귀 배치, 이른 삼삼 침입, 흑 첫 수 삼삼)
- 처음 k수 전체의 결합 엔트로피 검정, 엔트로피 추정량 점검, 정확 JS 검정
- k = 2, 3, 5의 Zipf·Heaps 지수
- 3×3 패턴의 엔트로피 비교
- 100수째 외의 시점으로 넓힌 위상 분석
- 모든 위약 대조

표본과 설정을 바꾼 강건성 분석에서 H1(7개 조건)과 H4(5개 조건)의 판정은 모두 같았습니다. H2 가운데 초반 수순 부분은 4개 조건 중 3개에서, H3은 7개 중 1개에서 판정이 바뀌었습니다([표](results/tables/table_robustness_verdicts.csv)).

## 재현 방법

Python 3.14에서 실행합니다.

```bash
git clone https://github.com/LeeJinHyuck02/MDS-project.git
cd MDS-project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

```bash
python tasks.py test                        # 단위 테스트
python tasks.py data --sample 0.01          # 대국 1%로 데이터 단계 시험 실행
python tasks.py all                         # 다운로드부터 요약까지 전체 실행
python scripts/45_p4_placebo.py --gap 0     # 위약 대조의 민감도 분석(all에 포함되지 않음)
```

- `p1`, `p2`, `p3`, `p4`, `robust`, `posthoc`, `summary`로 단계별 실행도 할 수 있습니다.
- `--sample`은 데이터 단계 확인용입니다. 연도별 대국 수가 부족하면 이후 단계는 오류로 멈춥니다(1%에서는 `p1`부터). 결과는 `data/sample/`과 `results/sample/`에 따로 저장됩니다.
- 전체 실행은 `results/`의 파일을 덮어씁니다.
- 설정은 모두 [config.yaml](config.yaml)에 있고, 난수는 그 안의 `seed`로 고정됩니다.

## 폴더 구조

```
config.yaml      분석 설정
tasks.py         실행기
scripts/         단계별 실행 스크립트(번호 순서)
src/goera/       분석 모듈: SGF 파싱, 대국 재생, 대칭, 엔트로피, 멱법칙, TDA, 분류, 통계
tests/           단위 테스트
results/         요약(JSON), 표(CSV), 그림(PNG, PDF)
```

## 한계

- 일본 기전 중심의 자료라서 한국과 중국의 프로 바둑으로 일반화하기 어렵습니다.
- 관찰 연구이므로 인과를 단정할 수 없습니다. 위약 대조도 기전 구성의 변화처럼 같은 시기에 일어난 다른 변화와 AI의 효과를 구별하지 못합니다.
- 연도당 약 1,000국으로는 6수 이후의 수순 엔트로피를 믿을 만하게 추정할 수 없어, 중반 이후의 수 선택은 착점 주변 3×3 모양으로만 쟀습니다.
- AUC 0.952는 과도기 2년을 뺀 비교에서 나온 값입니다. 절댓값보다 위약과의 차이와 감소 추세를 보는 것이 적절합니다.

## 참고 문헌

- Beheim, B. (2025). Opening strategies in the game of Go from feudalism to superhuman AI. *Evolutionary Human Sciences*, 7, e28. [doi:10.1017/ehs.2025.10016](https://doi.org/10.1017/ehs.2025.10016)
- Brouwer, A. E. (2026). *Go game collection*. CWI. <https://homepages.cwi.nl/~aeb/go/games/>
- Choi, S., Kang, H., Kim, N., & Kim, J. (2025). How does artificial intelligence improve human decision-making? Evidence from the AI-powered Go program. *Strategic Management Journal*, 46(6), 1523–1554. [doi:10.1002/smj.3694](https://doi.org/10.1002/smj.3694)
- Choi, S., Kang, H., Kim, N., & Kim, J. (2025). The dual edges of AI: Advancing knowledge while reducing diversity. *PNAS Nexus*, 4(5), pgaf138. [doi:10.1093/pnasnexus/pgaf138](https://doi.org/10.1093/pnasnexus/pgaf138)
- Shin, M., Kim, J., van Opheusden, B., & Griffiths, T. L. (2023). Superhuman artificial intelligence can improve human decision-making by increasing novelty. *PNAS*, 120(12), e2214840120.
