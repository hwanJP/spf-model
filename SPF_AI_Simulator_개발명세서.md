# SPF AI Simulator - 개발 명세서

## 📋 문서 정보
- **작성일**: 2025-01-22
- **버전**: v1.0
- **목적**: 팀별 SPF 예측 기능 추가 개발

---

## 1. 프로젝트 개요

### 1.1 배경
현재 SPF AI Simulator는 166개 전체 성분 함량을 입력해야만 SPF 예측이 가능합니다. 
그러나 **피부연구팀**은 UV 필터 16종의 함량 정보만 파악 가능하고, **제형연구팀**만 전체 성분 정보를 알 수 있습니다.
이러한 업무 특성을 반영하여 팀별로 입력 방식을 분리합니다.

### 1.2 목표
- 피부연구팀: UV 필터 16종만 입력하여 SPF 예측 (참고용)
- 제형연구팀: 기존과 동일하게 전체 166개 성분 입력하여 SPF 예측
- 레시피 최적화: 기존 기능 유지

### 1.3 모델 정보
| 항목 | 값 |
|------|-----|
| 모델 파일 | `model_1차_SPF50to62_122x166.pkl` |
| 모델 타입 | LinearRegression |
| 입력 피처 | 166개 성분 함량 |
| 출력 | SPF 예측값 |
| 학습 데이터 | 122개 제품 |
| 유효 SPF 범위 | 50 ~ 62 |

---

## 2. 현재 앱 구조

### 2.1 기존 파일
```
app_spf.py                    # 메인 Streamlit 앱
model_1차_SPF50to62_122x166.pkl   # 학습된 모델
template_피부연구팀_INPUT_성분_SPF57.csv  # 입력 템플릿
```

### 2.2 기존 Tab 구조
```
Tab 1: SPF 예측 (성분 입력)      → 166개 전체 성분 입력
Tab 2: 레시피 시뮬레이터         → 목표 SPF 입력 → 최적 배합비 역산
```

### 2.3 변경 후 Tab 구조
```
Tab 1: 피부연구팀 (UV필터 입력)   → 16종 UV 필터만 입력 (신규)
Tab 2: 제형연구팀 (전체 성분)     → 166개 전체 성분 입력 (기존 Tab1 이동)
Tab 3: 레시피 최적화             → 기존 Tab2 유지
```

---

## 3. 추가 데이터 파일

### 3.1 uv_filter_master.csv
UV 필터 16종 마스터 정보

| 컬럼명 | 타입 | 설명 |
|--------|------|------|
| code | string | 성분 약어 (TIO2, ZNO 등) |
| inci_name | string | 영문 INCI명 (모델 피처명과 일치) |
| kor_name | string | 국문명 (화면 표시용) |
| category | string | 카테고리 (physical/organic_uvb/organic_uva/broad_spectrum) |
| spectrum | string | 차단 범위 (UVA/UVB/UVA+UVB) |
| reg_max | float | 규제 최대 함량 (%) |
| model_coef | float | 모델 계수 |
| data_mean | float | 학습데이터 평균 함량 (%) |
| data_min | float | 학습데이터 최소 함량 (%) |
| data_max | float | 학습데이터 최대 함량 (%) |
| feature_idx | int | 모델 피처 인덱스 (-1이면 모델에 없음) |

**데이터 (16행)**:
```csv
code,inci_name,kor_name,category,spectrum,reg_max,model_coef,data_mean,data_min,data_max,feature_idx
TIO2,TITANIUM DIOXIDE,티타늄디옥사이드,physical,UVA+UVB,25.0,15.3136,1.0603,0.0,11.175,22
ZNO,ZINC OXIDE,징크옥사이드,physical,UVA+UVB,25.0,5.2044,5.9425,0.0,22.44,23
EHT,ETHYLHEXYL TRIAZONE,에칠헥실트리아존,organic_uvb,UVB,5.0,32.3121,1.266,0.0,4.0,16
DEBT,DIETHYLHEXYL BUTAMIDO TRIAZONE,디에칠헥실부타미도트리아존,organic_uvb,UVB,10.0,-166.0429,0.0885,0.0,1.2,136
HMS,HOMOSALATE,호모살레이트,organic_uvb,UVB,15.0,-22.9419,2.2721,0.0,13.6,36
EHS,ETHYLHEXYL SALICYLATE,에칠헥실살리실레이트,organic_uvb,UVB,5.0,-2.9565,1.2107,0.0,4.5,28
EHMC,ETHYLHEXYL METHOXYCINNAMATE,에칠헥실메톡시신나메이트,organic_uvb,UVB,10.0,30.0691,0.322,0.0,6.8,137
OCR,OCTOCRYLENE,옥토크릴렌,organic_uvb,UVB,10.0,77.6874,0.8279,0.0,9.0,87
PS15,POLYSILICONE-15,폴리실리콘-15,organic_uvb,UVB,10.0,84.1591,0.3303,0.0,4.0,61
PBSA,PHENYLBENZIMIDAZOLE SULFONIC ACID,페닐벤즈이미다졸설포닉애씨드,organic_uvb,UVB,8.0,0.0,0.0,0.0,0.0,-1
DHHB,DIETHYLAMINO HYDROXYBENZOYL HEXYL BENZOATE,디에칠아미노하이드록시벤조일헥실벤조에이트,organic_uva,UVA,10.0,17.8181,1.2168,0.0,5.0,13
BMBM,BUTYL METHOXYDIBENZOYLMETHANE,부틸메톡시디벤조일메탄,organic_uva,UVA,5.0,-33.5584,0.3615,0.0,4.0,73
DTS,DROMETRIZOLE TRISILOXANE,드로메트리졸트리실록산,organic_uva,UVA,15.0,-128.2468,0.3074,0.0,2.8,68
BEMT,BIS-ETHYLHEXYLOXYPHENOL METHOXYPHENYL TRIAZINE,비스-에칠헥실옥시페놀메톡시페닐트리아진,broad_spectrum,UVA+UVB,10.0,-61.4626,0.4743,0.0,3.0,27
MBBT,METHYLENE BIS-BENZOTRIAZOLYL TETRAMETHYLBUTYLPHENOL,메칠렌비스-벤조트리아졸릴테트라메칠부틸페놀,broad_spectrum,UVA+UVB,10.0,239.7128,0.4693,0.0,2.5,54
TDSA,TEREPHTHALYLIDENE DICAMPHOR SULFONIC ACID,테레프탈릴리덴디캠퍼설포닉애씨드,broad_spectrum,UVA+UVB,10.0,-145.7558,0.2557,0.0,4.2009,82
```

### 3.2 other_features_default.csv
UV 필터 제외 나머지 151개 성분의 기본값 (학습데이터 평균)

| 컬럼명 | 타입 | 설명 |
|--------|------|------|
| feature_idx | int | 모델 피처 인덱스 |
| inci_name | string | 영문 INCI명 |
| model_coef | float | 모델 계수 |
| default_value | float | 기본값 (학습데이터 평균) |

**용도**: 피부연구팀 예측 시 UV 필터 외 성분은 이 기본값으로 고정

---

## 4. Tab 1: 피부연구팀 상세 설계

### 4.1 화면 구성

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  🧪 피부연구팀 - UV 필터 함량 기반 SPF 예측                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ⚠️ 안내 메시지 (st.info)                                                    │
│  "사용하는 UV 필터만 선택 후 함량을 입력하세요. (평균 3~4종 사용)"              │
│  "나머지 150개 성분은 학습데이터 평균값으로 자동 적용됩니다."                   │
│  "예측값은 참고용이며, 실제 제형에 따라 오차가 발생할 수 있습니다."             │
│                                                                             │
├───────────────────────────────────┬─────────────────────────────────────────┤
│  [좌측 컬럼 - col1]               │  [우측 컬럼 - col2]                      │
│  비율: 6                          │  비율: 4                                 │
├───────────────────────────────────┼─────────────────────────────────────────┤
│                                   │                                         │
│  st.subheader("UV 필터 선택 및    │  st.subheader("예측 결과")              │
│               함량 입력")         │                                         │
│                                   │  ┌─────────────────────────────────┐   │
│  ┌──────────────────────────────┐ │  │ st.metric("예측 SPF", value)    │   │
│  │ 📁 물리적 차단제 (Expander)  │ │  │                                 │   │
│  │ ☐ 티타늄디옥사이드           │ │  │ 예측 SPF: 57.3                  │   │
│  │ ☑ 징크옥사이드    [15.0] %   │ │  │                                 │   │
│  └──────────────────────────────┘ │  │ st.caption("참고용 예측값")     │   │
│                                   │  └─────────────────────────────────┘   │
│  ┌──────────────────────────────┐ │                                         │
│  │ 📁 유기 UVB 차단제 (Expander)│ │  ┌─────────────────────────────────┐   │
│  │ ☑ 에칠헥실트리아존  [3.0] %  │ │  │ 📋 입력 요약                    │   │
│  │ ☐ 디에칠헥실부타미도트리아존 │ │  │                                 │   │
│  │ ☐ 호모살레이트               │ │  │ 선택 성분: 3종                  │   │
│  │ ☐ 에칠헥실살리실레이트       │ │  │ UV필터 합계: 20.5%             │   │
│  │ ☐ 에칠헥실메톡시신나메이트   │ │  │ 기타성분(고정): 79.5%          │   │
│  │ ☐ 옥토크릴렌                 │ │  │ 전체 합계: 100.0%              │   │
│  │ ☐ 폴리실리콘-15              │ │  └─────────────────────────────────┘   │
│  │ ☐ 페닐벤즈이미다졸설포닉애씨드│ │                                         │
│  └──────────────────────────────┘ │                                         │
│                                   │                                         │
│  ┌──────────────────────────────┐ │                                         │
│  │ 📁 유기 UVA 차단제 (Expander)│ │                                         │
│  │ ☑ 디에칠아미노... [2.5] %    │ │                                         │
│  │ ☐ 부틸메톡시디벤조일메탄     │ │                                         │
│  │ ☐ 드로메트리졸트리실록산     │ │                                         │
│  └──────────────────────────────┘ │                                         │
│                                   │                                         │
│  ┌──────────────────────────────┐ │                                         │
│  │ 📁 광범위 차단제 (Expander)  │ │                                         │
│  │ ☐ 비스-에칠헥실옥시페놀...   │ │                                         │
│  │ ☐ 메칠렌비스-벤조트리아졸릴..│ │                                         │
│  │ ☐ 테레프탈릴리덴...          │ │                                         │
│  └──────────────────────────────┘ │                                         │
│                                   │                                         │
│  [초기화 버튼]                    │                                         │
│                                   │                                         │
└───────────────────────────────────┴─────────────────────────────────────────┘
```

### 4.2 UI 컴포넌트 상세

#### 4.2.1 카테고리별 Expander
```python
categories = {
    'physical': '📁 물리적 차단제',
    'organic_uvb': '📁 유기 UVB 차단제', 
    'organic_uva': '📁 유기 UVA 차단제',
    'broad_spectrum': '📁 광범위 차단제 (UVA+UVB)'
}
```

#### 4.2.2 성분 입력 행 (체크박스 + 숫자 입력)
```python
# 각 성분별로 한 행에 체크박스와 number_input 배치
col_chk, col_name, col_input = st.columns([1, 5, 3])
with col_chk:
    selected = st.checkbox("", key=f"chk_{code}")
with col_name:
    st.write(kor_name)
with col_input:
    if selected:
        value = st.number_input(
            label="",
            min_value=0.0,
            max_value=reg_max,
            value=0.0,
            step=0.1,
            format="%.2f",
            key=f"input_{code}",
            label_visibility="collapsed"
        )
```

#### 4.2.3 예측 결과 표시
- `st.metric()`: 예측 SPF 값 크게 표시
- `st.caption()`: "참고용 예측값" 안내

#### 4.2.4 입력 요약 박스
- 선택된 성분 개수
- UV 필터 함량 합계
- 기타 성분 합계 (100 - UV필터 합계)
- 전체 합계

### 4.3 예측 로직

```python
def predict_spf_skin_research(uv_inputs: dict, uv_master: pd.DataFrame, other_defaults: pd.DataFrame, model) -> float:
    """
    피부연구팀용 SPF 예측 함수
    
    Parameters:
        uv_inputs: {inci_name: 함량(%)} 딕셔너리
                   예: {"ZINC OXIDE": 15.0, "ETHYLHEXYL TRIAZONE": 3.0}
        uv_master: UV 필터 마스터 DataFrame
        other_defaults: 기타 성분 기본값 DataFrame
        model: 학습된 모델
    
    Returns:
        predicted_spf: 예측 SPF 값
    """
    
    # 1. 전체 166개 피처 배열 생성 (기본값으로 초기화)
    n_features = 166
    feature_vector = np.zeros(n_features)
    
    # 2. 기타 성분 (151개)에 기본값(평균) 적용
    for _, row in other_defaults.iterrows():
        idx = int(row['feature_idx'])
        feature_vector[idx] = row['default_value']
    
    # 3. UV 필터 (15개, PBSA 제외)에 사용자 입력값 적용
    for inci_name, value in uv_inputs.items():
        uv_row = uv_master[uv_master['inci_name'] == inci_name]
        if not uv_row.empty:
            idx = int(uv_row['feature_idx'].values[0])
            if idx >= 0:  # feature_idx가 -1이면 모델에 없음
                feature_vector[idx] = value
    
    # 4. 모델 예측
    predicted_spf = model.predict([feature_vector])[0]
    
    return round(predicted_spf, 2)
```

### 4.4 입력 제약 조건

| 항목 | 조건 | 처리 방식 |
|------|------|----------|
| 개별 성분 최소값 | 0% | `min_value=0.0` |
| 개별 성분 최대값 | reg_max 값 | `max_value=reg_max` |
| 미선택 성분 | 0으로 처리 | 체크 해제 시 값 무시 |
| PBSA | 모델에 없음 | feature_idx=-1, 입력 무시 |

### 4.5 실시간 예측
- 사용자가 체크박스 또는 함량을 변경할 때마다 자동으로 예측 결과 갱신
- 별도 "예측 실행" 버튼 불필요

---

## 5. Tab 2: 제형연구팀 상세 설계

### 5.1 화면 구성

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  🔬 제형연구팀 - 전체 성분 함량 기반 SPF 예측                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ℹ️ 안내 메시지 (st.info)                                                    │
│  "전체 166개 성분 함량을 입력합니다."                                         │
│  "배합비 합계가 50% 이상이어야 예측이 가능합니다."                             │
│                                                                             │
├───────────────────────────────────┬─────────────────────────────────────────┤
│  [좌측 컬럼 - col1]               │  [우측 컬럼 - col2]                      │
│  비율: 5                          │  비율: 5                                 │
├───────────────────────────────────┼─────────────────────────────────────────┤
│                                   │                                         │
│  st.subheader("성분 배합비 입력") │  st.metric("Predicted SPF", value)      │
│                                   │                                         │
│  ┌──────────────────────────────┐ │  또는 에러 메시지:                       │
│  │ Toggle: CSV 파일 업로드      │ │  "예측 결과를 도출할 수 없습니다."       │
│  └──────────────────────────────┘ │                                         │
│                                   │                                         │
│  [CSV 업로드 모드일 때]           │                                         │
│  ┌──────────────────────────────┐ │                                         │
│  │ [CSV 템플릿 다운로드 버튼]   │ │                                         │
│  │                              │ │                                         │
│  │ 📎 파일 업로더               │ │                                         │
│  │                              │ │                                         │
│  │ ┌────────────────────────┐  │ │                                         │
│  │ │ feature    │ ratio     │  │ │                                         │
│  │ │────────────┼───────────│  │ │                                         │
│  │ │ WATER      │ 45.000    │  │ │                                         │
│  │ │ GLYCERIN   │  5.000    │  │ │                                         │
│  │ │ ...        │ ...       │  │ │                                         │
│  │ └────────────────────────┘  │ │                                         │
│  │ (st.data_editor)            │ │                                         │
│  └──────────────────────────────┘ │                                         │
│                                   │                                         │
│  [직접 입력 모드일 때]            │                                         │
│  ┌──────────────────────────────┐ │                                         │
│  │ st.data_editor              │ │                                         │
│  │ (166행 테이블)               │ │                                         │
│  └──────────────────────────────┘ │                                         │
│                                   │                                         │
│  배합비 합계: 87.5% ✅            │                                         │
│  (50% 미만 시 에러 표시)          │                                         │
│                                   │                                         │
└───────────────────────────────────┴─────────────────────────────────────────┘
```

### 5.2 기존 코드 재사용
- 기존 `app_spf.py`의 Tab 1 로직을 그대로 사용
- 탭 이름만 "제형연구팀"으로 변경
- 안내 문구 수정

### 5.3 예측 로직 (기존과 동일)

```python
def predict_spf_formulation(feature_values: np.array, model) -> float:
    """
    제형연구팀용 SPF 예측 함수 (기존 로직)
    
    Parameters:
        feature_values: 166개 성분 함량 배열
        model: 학습된 모델
    
    Returns:
        predicted_spf: 예측 SPF 값
    """
    predicted_spf = model.predict([feature_values])[0]
    return round(predicted_spf, 2)
```

### 5.4 입력 제약 조건 (기존과 동일)

| 항목 | 조건 | 처리 방식 |
|------|------|----------|
| 배합비 합계 | ≥ 50% | 미만 시 에러 메시지 |
| 개별 성분 | ≥ 0 | `min_value=0.0` |
| ratio 컬럼 | 숫자만 | 비숫자 입력 시 에러 |

---

## 6. Tab 3: 레시피 최적화 (기존 유지)

- 기존 `app_spf.py`의 Tab 2 로직 그대로 유지
- 탭 이름: "레시피 시뮬레이터 (목표 SPF 입력)"
- 변경 사항 없음

---

## 7. 파일 구조

### 7.1 수정/추가 파일

```
📁 프로젝트 루트
├── app_spf.py                           # 수정: Tab 구조 변경
├── model_1차_SPF50to62_122x166.pkl      # 기존 유지
├── template_피부연구팀_INPUT_성분_SPF57.csv  # 기존 유지 (제형연구팀용)
├── uv_filter_master.csv                 # 신규: UV 필터 16종 마스터
└── other_features_default.csv           # 신규: 기타 성분 기본값
```

### 7.2 데이터 파일 로드

```python
# 앱 상단에서 로드
UV_MASTER_PATH = "uv_filter_master.csv"
OTHER_DEFAULT_PATH = "other_features_default.csv"

@st.cache_data
def load_uv_master():
    return pd.read_csv(UV_MASTER_PATH)

@st.cache_data
def load_other_defaults():
    return pd.read_csv(OTHER_DEFAULT_PATH)
```

---

## 8. 주요 상수 및 설정

```python
# 기존 상수
DEBUG_MODE = False
MIN_STEP = 0.00001
SUM_RATIO = 50  # 배합비 최소합 (제형연구팀용)

# 신규 상수
APP_TITLE = "SPF AI Simulator"
TAB_NAMES = ["🧪 피부연구팀", "🔬 제형연구팀", "📊 레시피 최적화"]

# 카테고리 정의 (피부연구팀용)
CATEGORY_LABELS = {
    'physical': '📁 물리적 차단제',
    'organic_uvb': '📁 유기 UVB 차단제',
    'organic_uva': '📁 유기 UVA 차단제',
    'broad_spectrum': '📁 광범위 차단제 (UVA+UVB)'
}

CATEGORY_ORDER = ['physical', 'organic_uvb', 'organic_uva', 'broad_spectrum']
```

---

## 9. 구현 체크리스트

### 9.1 데이터 파일 준비
- [ ] `uv_filter_master.csv` 파일 배치
- [ ] `other_features_default.csv` 파일 배치

### 9.2 Tab 1 (피부연구팀) 구현
- [ ] UV 필터 마스터 로드 함수
- [ ] 기타 성분 기본값 로드 함수
- [ ] 카테고리별 Expander UI
- [ ] 체크박스 + 숫자 입력 컴포넌트
- [ ] 피부연구팀용 예측 함수
- [ ] 실시간 예측 결과 표시
- [ ] 입력 요약 표시
- [ ] 초기화 버튼

### 9.3 Tab 2 (제형연구팀) 구현
- [ ] 기존 Tab 1 코드 이동
- [ ] 탭 이름/안내문구 수정

### 9.4 Tab 3 (레시피 최적화)
- [ ] 기존 Tab 2 코드 유지
- [ ] 탭 순서만 변경

### 9.5 테스트
- [ ] 피부연구팀 탭 예측 테스트
- [ ] 제형연구팀 탭 예측 테스트 (기존 기능)
- [ ] 레시피 최적화 탭 테스트 (기존 기능)

---

## 10. 주의 사항

### 10.1 PBSA 성분 처리
- `PHENYLBENZIMIDAZOLE SULFONIC ACID`는 모델에 포함되지 않음
- `feature_idx = -1`
- 사용자가 선택/입력해도 예측에 반영되지 않음
- UI에는 표시하되, 비활성화 또는 안내 문구 추가 권장

### 10.2 피부연구팀 예측 정확도
- UV 필터 외 150개 성분이 학습데이터 평균으로 고정됨
- 실제 제형과 다를 수 있어 오차 발생 가능
- "참고용" 임을 명확히 안내

### 10.3 SPF 유효 범위
- 모델 학습 범위: SPF 50~62
- 이 범위를 벗어나는 예측값은 신뢰도 낮음

---

## 11. 참고: UV 필터 사용 패턴

### 11.1 제품당 평균 사용 개수
- 평균: 3~4종
- 최소: 1종
- 최대: 8종

### 11.2 자주 사용되는 조합
1. ZINC OXIDE 단독 (17건)
2. TITANIUM DIOXIDE + ZINC OXIDE (15건)
3. EHT + DHHB + DTS + MBBT (11건)
4. HMS + EHS + OCR + BMBM (11건)

---

## 12. 문의

개발 중 추가 질문이 있으면 요청해 주세요.
