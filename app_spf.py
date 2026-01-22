import streamlit as st
import numpy as np
import pandas as pd
import pickle
from scipy.optimize import minimize
import os
import jwt
import hashlib
import time
from datetime import datetime, timedelta
from streamlit_cookies_manager import EncryptedCookieManager


DEBUG_MODE = False
MIN_STEP = 0.00001
SUM_RATIO = 50 # 배합비 최소합

APP_TITLE = "SPF AI Simulator - 성분기준"

TEMPLATE_INPUT = "template_피부연구팀_INPUT_성분_SPF57.csv"
UV_MASTER_PATH = "uv_filter_master.csv"

PATH_MODEL_1 = "model_1차_SPF50to62_122x166.pkl"

# 카테고리 정의 (피부연구팀용)
CATEGORY_LABELS = {
    'physical': '물리적 차단제',
    'organic_uvb': '유기 UVB 차단제',
    'organic_uva': '유기 UVA 차단제',
    'broad_spectrum': '광범위 차단제 (UVA+UVB)'
}
CATEGORY_ORDER = ['physical', 'organic_uvb', 'organic_uva', 'broad_spectrum']

# =====================================
# 1) 모델 로더 (사용자 제공 pkl 구조와 동일 가정)
#    pkl: {"model": fitted_estimator
#           , "X": feature_cols
#           , "y": target_series_or_name
#           , "df": original_dataframe}
# =====================================
@st.cache_resource
def load_model(path: str):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    model = obj["model"]
    X = obj["X"]
    y = obj["y"]
    df = obj.get("df", None)

    # 독립변수 컬럼명 확정
    if isinstance(df, pd.DataFrame):
        if isinstance(X, (list, tuple, pd.Index)):
            feature_columns = list(X)
        else:
            # 예비: 맨 끝 n개가 feature라고 가정 (잘 안쓰길 권장)
            n_features = model.n_features_in_ if hasattr(model, "n_features_in_") else None
            if n_features is not None and df.shape[1] >= n_features:
                feature_columns = list(df.columns[-n_features:])
            else:
                feature_columns = list(df.columns)
        X_train = df[feature_columns].copy()
    else:
        # df가 없는 경우는 사용자가 CSV 입력으로 대체해야 함
        feature_columns = list(X) if isinstance(X, (list, tuple, pd.Index)) else None
        X_train = None

    return model, feature_columns, X_train, df, y

# =====================================
# 1-2) UV 필터 마스터 및 기타 성분 기본값 로드
# =====================================
@st.cache_data
def load_uv_master():
    """UV 필터 16종 마스터 로드"""
    return pd.read_csv(UV_MASTER_PATH)

# =====================================
# 1-3) 피부연구팀용 SPF 예측 함수
# =====================================
def predict_spf_skin_research(uv_inputs: dict, uv_master: pd.DataFrame, model, n_features: int = 166) -> float:
    """
    피부연구팀용 SPF 예측 함수
    UV 필터만 입력받고 나머지 성분은 0으로 처리

    Parameters:
        uv_inputs: {inci_name: 함량(%)} 딕셔너리
        uv_master: UV 필터 마스터 DataFrame
        model: 학습된 모델
        n_features: 전체 피처 수

    Returns:
        predicted_spf: 예측 SPF 값
    """
    # 1. 전체 피처 배열 생성 (전부 0으로 초기화)
    feature_vector = np.zeros(n_features)

    # 2. UV 필터에 사용자 입력값 적용
    for inci_name, value in uv_inputs.items():
        uv_row = uv_master[uv_master['inci_name'] == inci_name]
        if not uv_row.empty:
            idx = int(uv_row['feature_idx'].values[0])
            if idx >= 0:  # feature_idx가 -1이면 모델에 없음
                feature_vector[idx] = value

    # 3. 모델 예측
    predicted_spf = model.predict([feature_vector])[0]

    return round(predicted_spf, 2)

# =====================================
# 2) 최적화 함수들
# =====================================
EPSILON = 0.00001  # must-use 성분 하한
REL_FTOL = 1e-9

def _bounds_from_data(X_train: pd.DataFrame, total=100.0):
    """데이터 분포 기반 하한/상한 생성"""
    desc = X_train.describe().loc[["min", "max"], :].T.values.astype(float)
    b = np.nan_to_num(desc, nan=0.0)
    # 데이터에 음수가 있으면 0으로 올림
    b[:, 0] = np.maximum(b[:, 0], 0.0)
    # 극단치 안전장치: 상한이 너무 크면 total로 캡
    b[:, 1] = np.minimum(b[:, 1], total)
    return b

def _apply_must_use(bounds: np.ndarray, must_idx):
    if not must_idx:
        return bounds
    b = bounds.copy()
    for i in must_idx:
        lb, ub = b[i]
        if ub <= 0:
            continue
        lb = max(lb, EPSILON)
        if lb >= ub:
            lb = max(EPSILON, ub * 0.5)
        b[i] = [lb, ub]
    return b

def _feasible_x0(lb, ub, total=100.0, x0=None):
    lb = lb.astype(float); ub = ub.astype(float)
    if x0 is not None:
        x = np.clip(np.array(x0, dtype=float), lb, ub)
    else:
        x = lb.copy()
    # 남은 용량을 상한-하한 비율로 분배
    rem = total - x.sum()
    cap = ub - lb
    cap_sum = cap.sum()
    if cap_sum > 0:
        x = x + cap * (rem / cap_sum)
    # 정밀 스케일
    s = x.sum()
    if s > 0:
        x = x * (total / s)
    return np.clip(x, lb, ub)

def _run_slsqp(model, target_spf, bounds, total=100.0, x0=None):
    lb = bounds[:, 0]; ub = bounds[:, 1]
    if not (lb.sum() <= total + 1e-6 and ub.sum() >= total - 1e-6):
        return None, None

    cons = ({"type": "eq", "fun": lambda x: np.sum(x) - total},)

    def objective(x):
        pred = float(model.predict([x])[0])
        # 목표가 0 근처가 아니므로 상대오차 제곱을 사용
        if abs(target_spf) > 1e-8:
            return ((pred - target_spf) / target_spf) ** 2
        else:
            return (pred - target_spf) ** 2

    try:
        res = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 1000, "ftol": REL_FTOL},
        )
    except Exception as e:
        return None, None

    if not res.success:
        return None, res
    x_opt = res.x
    y_pred = float(model.predict([x_opt])[0])
    return (x_opt, y_pred, res), None


# 정규화 로직
# 데이터에 존재하는 가장 현실적인 범위 안에서 랜덤 조성을 여러 개 만든 뒤,
# 이 조성들을 시작점으로 SLSQP 최적화를 여러 번 시도하여
# local minimum을 피하면서 가장 좋은 해를 찾기 위함.

def optimize_spf(model, X_train: pd.DataFrame, target_spf: float, total=100.0, must_use_idx=None, n_starts=10, relax=True):
    n_features = X_train.shape[1]
    # 1) 기본 bounds: 데이터 분포
    bounds = _bounds_from_data(X_train, total=total)
    bounds = _apply_must_use(bounds, must_use_idx or [])

    # 다중 시작점
    results = []
    rng = np.random.default_rng(42)
    for k in range(n_starts):

        lb, ub = bounds[:, 0], bounds[:, 1]

        # 초기값: 데이터상 모든 성분의 최소/최대가 동일할 경우 균등배합에서 시작
        if (ub - lb).sum() <= 1e-9:
            x0 = np.full(n_features, total / n_features)
        else:
            u = rng.random(n_features)
            x0 = lb + u * (ub - lb)
            # 합 100 맞춤
            s = x0.sum()
            if s > 0:
                x0 = x0 * (total / s)
            x0 = np.clip(x0, lb, ub) # 정규화 후 일부 성분이 데이터 최대치보다 높아질 경우, 데이터 범위 안에서만 허용되도록 수정

        out, err = _run_slsqp(model, target_spf, bounds, total=total, x0=x0)
        if out is not None:
            x_opt, y_pred, res = out
            loss = ((y_pred - target_spf) / max(abs(target_spf), 1e-6)) ** 2
            results.append((loss, x_opt, y_pred, res))

    # 필요시 완화 bounds 재시도
    if relax and not results:
        bounds2 = np.array([[0.0, total]] * n_features, dtype=float)
        bounds2 = _apply_must_use(bounds2, must_use_idx or [])
        for k in range(n_starts):
            # 균등 초기값
            x0 = np.full(n_features, total / n_features)
            out, err = _run_slsqp(model, target_spf, bounds2, total=total, x0=x0)
            if out is not None:
                x_opt, y_pred, res = out
                loss = ((y_pred - target_spf) / max(abs(target_spf), 1e-6)) ** 2
                results.append((loss, x_opt, y_pred, res))

    results.sort(key=lambda t: t[0])
    return results



# =====================================
# 로그인 관련 함수들
# =====================================
# 하드코딩된 로그인 정보
VALID_USERNAME = "kolmar123@kolmar.co.kr"
VALID_PASSWORD = "kolmar123"

# 쿠키 관리자 초기화
cookies = EncryptedCookieManager(
    prefix="streamlit_login_",
    password=os.getenv("COOKIE_PASSWORD", "default_password_change_in_production")
)

# JWT 설정
JWT_SECRET = os.getenv("JWT_SECRET", "your-secret-key-change-in-production")
SESSION_DURATION = int(os.getenv("SESSION_DURATION", "86400"))  # 24시간 (초 단위)

def hash_password(password):
    """비밀번호를 SHA256으로 해시화"""
    return hashlib.sha256(password.encode()).hexdigest()

def create_jwt_token(email):
    """JWT 토큰 생성"""
    payload = {
        'email': email,
        'exp': datetime.utcnow() + timedelta(seconds=SESSION_DURATION),
        'iat': datetime.utcnow()
    }
    return jwt.encode(payload, JWT_SECRET, algorithm='HS256')

def verify_jwt_token(token):
    """JWT 토큰 검증"""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=['HS256'])
        # 기존 토큰과의 호환성을 위해 'email' 또는 'username' 키 확인
        email = payload.get('email') or payload.get('username')
        return email
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None

def check_login(email, password):
    """로그인 확인 (하드코딩된 사용자 정보 사용)"""
    if email == VALID_USERNAME and password == VALID_PASSWORD:
        return True, "로그인 성공"
    else:
        return False, "아이디 또는 비밀번호가 올바르지 않습니다."

def login_user(email, password):
    """사용자 로그인 처리"""
    success, message = check_login(email, password)
    if success:
        token = create_jwt_token(email)
        cookies['auth_token'] = token
        cookies.save()
        return True
    return False

def logout_user():
    """사용자 로그아웃 처리"""
    try:
        # 1. 쿠키에서 auth_token 완전 삭제
        if 'auth_token' in cookies:
            cookies['auth_token'] = ""  # 빈 문자열로 설정
            del cookies['auth_token']    # 키 자체를 삭제
            cookies.save()

        # 2. 세션 상태 초기화
        if 'logged_in' in st.session_state:
            del st.session_state['logged_in']
        if 'username' in st.session_state:
            del st.session_state['username']

    except Exception as e:
        print(f"로그아웃 중 오류 발생: {e}")
        # 오류가 발생해도 강제로 세션 상태 초기화
        if 'logged_in' in st.session_state:
            del st.session_state['logged_in']
        if 'username' in st.session_state:
            del st.session_state['username']

def check_authentication():
    """인증 상태 확인"""
    # 쿠키가 준비되지 않았으면 False 반환
    if not cookies.ready():
        return False

    # 세션 상태에서 인증 확인
    if st.session_state.get('logged_in', False):
        return True

    # 쿠키에서 토큰 확인
    if 'auth_token' in cookies and cookies['auth_token']:
        try:
            email = verify_jwt_token(cookies['auth_token'])
            if email:
                st.session_state['logged_in'] = True
                st.session_state['username'] = email
                return True
            else:
                # 토큰이 만료되었거나 유효하지 않음
                logout_user()
        except Exception as e:
            # 토큰 검증 중 오류 발생시 로그아웃
            print(f"토큰 검증 오류: {e}")
            logout_user()

    return False

def show_login_page():
    """로그인 페이지 (사이드바 없음)"""
    # 사이드바 숨기기
    st.markdown("""
        <style>
        [data-testid="stSidebar"] {
            display: none;
        }
        </style>
    """, unsafe_allow_html=True)

    st.set_page_config(layout="centered", page_title="로그인", initial_sidebar_state="collapsed")

    st.title("로그인")
    st.markdown("---")

    with st.form("login_form"):
        st.markdown("### 로그인 정보를 입력해주세요")
        email = st.text_input("이메일", placeholder="이메일을 입력하세요")
        password = st.text_input("비밀번호", type="password", placeholder="비밀번호를 입력하세요")

        submit_button = st.form_submit_button("로그인", use_container_width=True)

        if submit_button:
            if email and password:
                success = login_user(email, password)
                if success:
                    st.session_state.logged_in = True
                    st.session_state.username = email
                    st.success("로그인 성공!")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("이메일 또는 비밀번호가 올바르지 않습니다.")
            else:
                st.warning("이메일과 비밀번호를 모두 입력해주세요.")


def update_checklist(index, key_check):
    """체크박스 상태 변경 시, st.session_state.all_checklist_state 업데이트하는 콜백 함수"""
    # 체크박스의 새로운 상태는 st.session_state[f"{key_check}_{index}"]에 저장되어 있음
    st.session_state.all_checklist_state[index] = st.session_state[f"{key_check}_{index}"]

# 검색기능
def expander_search_checklist(ingredients, expander_name, key_check, key_search):
    # 1. 모든 항목의 체크 상태를 저장할 전역 상태 초기화
    if "all_checklist_state" not in st.session_state:
        # ingredients 길이만큼 False로 초기화
        st.session_state.all_checklist_state = [False] * len(ingredients)

    with st.expander(expander_name):
        # 검색창 입력 시 Streamlit 앱이 재실행됨
        query = st.text_input("검색", value="", key=key_search).upper()

        must_use_idx = []
        for i, name in enumerate(ingredients):
            # 2. 검색 조건에 맞지 않으면 체크박스를 표시하지 않고 다음 항목으로 이동
            if query and query not in name.upper():
                continue

            # 3. 체크박스 생성 및 상태 처리
            # - key: 각 항목 고유의 키 (i를 포함)
            # - value: 세션 상태에 저장된 현재 선택 상태를 불러옴
            # - on_change: 체크 상태 변경 시 콜백 함수(update_checklist) 호출
            is_checked = st.checkbox(
                label=name,
                value=st.session_state.all_checklist_state[i], # 저장된 값 사용
                key=f"{key_check}_{i}",
                on_change=update_checklist,
                args=(i, key_check) # 콜백 함수에 전달할 인자
            )

            # 4. 현재 표시된/필터링된 항목 중 체크된 항목의 인덱스 수집
            if is_checked:
                must_use_idx.append(i)

        # 5. 결과를 st.session_state에 저장 (선택 사항, 반환값으로도 사용 가능)
        # st.session_state.checklist = must_use_idx

    return must_use_idx



# =====================================
# 인증 확인 및 로그인 페이지 처리
# =====================================
# 쿠키 로드
if not cookies.ready():
    st.stop()

# 로그인 상태 확인
if not check_authentication():
    show_login_page()
    st.stop()

# 페이지 설정 (인증 확인 후)
st.set_page_config(layout="wide", page_title=APP_TITLE, initial_sidebar_state="expanded")

# =====================================
# 3) UI
# =====================================
# 로그아웃 버튼 (사이드바)
with st.sidebar:
    st.markdown("### 현재 모드")
    st.info("**성분 기준** 분석")
    st.markdown("---")
    st.markdown("### 사용자 정보")
    if st.session_state.get('username'):
        st.caption(f"로그인: {st.session_state['username']}")
    if st.button("로그아웃", type="secondary", use_container_width=True):
        logout_user()
        st.success("로그아웃되었습니다.")
        time.sleep(1)
        st.rerun()

st.subheader(APP_TITLE)
st.caption("UV 필터 또는 전체 성분 함량을 입력하여 SPF를 예측하고, 목표 SPF에 맞는 최적 배합비를 찾는 AI Simulator입니다.")

# =====================================
# LOAD MODEL & DATA
# =====================================
try:
    model, feature_cols, X_train, df, yname = load_model(PATH_MODEL_1)
    st.session_state["model_loaded"] = True
    st.session_state["model"] = model
    st.session_state["feature_cols"] = feature_cols
    st.session_state["X_train"] = X_train
    st.session_state["df"] = df
except Exception as e:
    st.error(f"모델 로드 실패: {e}")
    st.session_state["model_loaded"] = False

# UV 필터 마스터 로드
try:
    uv_master = load_uv_master()
    st.session_state["uv_master"] = uv_master
except Exception as e:
    st.error(f"UV 필터 데이터 로드 실패: {e}")
    uv_master = None

if DEBUG_MODE:
    with st.expander("모델/데이터 정보", expanded=False):
        if feature_cols is not None:
            st.write(f"학습 대상 Feature 수: **{len(feature_cols)}**")
        else:
            st.warning("Feature 목록을 확인할 수 없습니다.")
        if X_train is not None:
            st.write("학습 데이터 통계(일부):")
            st.dataframe(X_train.describe().T.round(3))

# =====================================
# SESSION STATE
# =====================================

if st.session_state.get("model_loaded", False):
    model = st.session_state["model"]
    feature_cols = st.session_state["feature_cols"]
    X_train = st.session_state["X_train"]
    df = st.session_state["df"]

    # 3개 탭으로 변경
    tab_1, tab_2, tab_3 = st.tabs(["피부연구팀 (유효성분 입력)", "제형연구팀 (전체 성분)", "레시피 최적화 (목표 SPF 입력)"])

    ##########################################
    # Tab 1: 피부연구팀 - 유효성분 함량 기반 SPF 예측
    ##########################################
    with tab_1:
        st.markdown("### 피부연구팀 - 유효성분 함량 기반 SPF 예측")

        # 안내 메시지
        st.warning("""
**주의사항:**
- UV 필터 성분만으로 SPF를 예측합니다. (기타 성분은 0으로 처리)
- 모델이 166개 전체 성분으로 학습되어, UV 필터만 입력 시 오차가 클 수 있습니다.
- 정확한 예측은 **제형연구팀 탭**에서 전체 성분을 입력해주세요.
        """)

        if uv_master is not None:
            col1, col2 = st.columns([6, 4])

            with col1:
                with st.form(key="uv_form"):
                    st.markdown("#### 유효성분 함량 입력")

                    # 유효성분 리스트 표시 (모델에 없는 성분 제외)
                    uv_input_values = {}
                    for _, row in uv_master.iterrows():
                        code = row['code']
                        inci_name = row['inci_name']
                        kor_name = row['kor_name']
                        reg_max = row['reg_max']
                        feature_idx = row['feature_idx']

                        # 모델에 없는 성분은 제외
                        if feature_idx == -1:
                            continue

                        col_name, col_input = st.columns([5, 2])

                        with col_name:
                            st.caption(f"{kor_name} ({inci_name})")

                        with col_input:
                            value = st.number_input(
                                label=f"{code} 함량",
                                min_value=0.0,
                                max_value=float(reg_max),
                                value=0.0,
                                step=0.1,
                                format="%.2f",
                                key=f"uv_form_input_{code}",
                                label_visibility="collapsed"
                            )
                            uv_input_values[inci_name] = value

                    # 예측 실행 버튼
                    predict_btn = st.form_submit_button("SPF 예측 실행", type="primary", use_container_width=True)

            with col2:
                st.markdown("#### 예측 결과")

                # 입력된 유효성분 수집 (0보다 큰 값만)
                uv_inputs = {k: v for k, v in uv_input_values.items() if v > 0}

                # 입력 요약
                uv_sum = sum(uv_inputs.values()) if uv_inputs else 0

                st.markdown("##### 입력 요약")
                st.write(f"- 입력 성분: **{len(uv_inputs)}종**")
                st.write(f"- 유효성분 합계: **{uv_sum:.2f}%**")

                st.markdown("---")

                if predict_btn:
                    if uv_inputs:
                        # SPF 예측
                        try:
                            predicted_spf = predict_spf_skin_research(
                                uv_inputs,
                                uv_master,
                                model,
                                n_features=len(feature_cols)
                            )

                            # 예측 결과를 세션에 저장
                            st.session_state["uv_predicted_spf"] = predicted_spf
                            st.session_state["uv_predicted_inputs"] = uv_inputs.copy()

                        except Exception as e:
                            st.error(f"예측 오류: {e}")
                            st.session_state["uv_predicted_spf"] = None
                    else:
                        st.warning("유효성분 함량을 1개 이상 입력해주세요.")
                        st.session_state["uv_predicted_spf"] = None

                # 저장된 예측 결과 표시
                if "uv_predicted_spf" in st.session_state and st.session_state["uv_predicted_spf"] is not None:
                    predicted_spf = st.session_state["uv_predicted_spf"]
                    st.metric("예측 SPF", f"{predicted_spf:.2f}")
                    st.caption("참고용 예측값입니다.")

                    # SPF 범위 경고
                    if predicted_spf < 50 or predicted_spf > 62:
                        st.warning("예측값이 모델 학습 범위(SPF 50~62)를 벗어났습니다. 신뢰도가 낮을 수 있습니다.")
                else:
                    st.info("유효성분 함량 입력 후 예측 실행 버튼을 눌러주세요.")
        else:
            st.error("유효성분 데이터를 로드할 수 없습니다. 파일을 확인해주세요.")

    ##########################################
    # Tab 2: 제형연구팀 - 전체 성분 함량 기반 SPF 예측
    ##########################################
    with tab_2:
        st.markdown("### 제형연구팀 - 전체 성분 함량 기반 SPF 예측")

        st.info("""
**안내사항:**
- 전체 166개 성분 함량을 입력합니다.
- 배합비 합계가 50% 이상이어야 예측이 가능합니다.
        """)

        col1_l, col1_r = st.columns([5, 5])

        with col1_l:
            st.subheader("성분 배합비 입력")
            toggle_on_csv = st.toggle("CSV 파일 업로드", key="toggle_csv_tab2")
            edited_df = None
            upload_ok = False
            valid_ratio_numeric = False
            ratio_sum = None
            df_to_edit = pd.read_csv(TEMPLATE_INPUT) # 템플릿 파일 로드

            # 입력방법1: CSV 업로드
            if toggle_on_csv:
                # 템플릿 다운로드
                csv_template = df_to_edit.iloc[:,:2].to_csv(index=False, encoding="utf-8-sig")
                st.download_button("CSV 템플릿 다운로드하기", data=csv_template, file_name=f"template_input_spf.csv", mime="text/csv", key="download_template_tab2")

                uploaded = st.file_uploader("CSV를 업로드하세요", type=["csv"], key="uploader_tab2")
                if uploaded is not None:
                    df_csv = pd.read_csv(uploaded)
                    required_cols = {"feature", "ratio"}
                    if not required_cols.issubset(df_csv.columns):
                        st.error("CSV에 feature, ratio 컬럼이 모두 존재해야 합니다.")
                    else:
                        upload_ok = True
                        edited_df = df_csv[list(required_cols)]

                        edited_df = st.data_editor(
                            edited_df,
                            hide_index=True,
                            column_config={
                                "ratio": st.column_config.NumberColumn(
                                    "ratio",
                                    min_value=0.0,
                                    step=MIN_STEP,
                                    format="%.4f",
                                )
                            },
                            key="editor_csv_tab2"
                        )

                        # 제어: 수치형
                        ratio_numeric = pd.to_numeric(edited_df["ratio"], errors="coerce")
                        if ratio_numeric.isna().any():
                            st.error("ratio 컬럼은 숫자만 입력할 수 있습니다.")
                            upload_ok = False
                        else:
                            edited_df["ratio"] = ratio_numeric
                            valid_ratio_numeric = True

            # 입력방법2: 화면입력
            else:
                edited_df = st.data_editor(
                    df_to_edit.iloc[:,:2],
                    hide_index=True,
                    column_config={
                        "ratio": st.column_config.NumberColumn(
                            "ratio",
                            min_value=0.0,
                            step=MIN_STEP,
                            format="%.4f",
                        )
                    },
                    key="editor_manual_tab2"
                )
                # 입력제어: ratio 수치형 입력
                ratio_numeric = pd.to_numeric(edited_df["ratio"], errors="coerce")
                if ratio_numeric.isna().any():
                    st.error("ratio 컬럼은 숫자만 입력해야 합니다.")
                else:
                    edited_df["ratio"] = ratio_numeric
                    valid_ratio_numeric = True
                upload_ok = True

            # 입력제어: ratio 배합비 합 > 50
            if upload_ok and edited_df is not None and valid_ratio_numeric:
                ratio_sum = float(edited_df["ratio"].sum())
                if ratio_sum < SUM_RATIO:
                    st.error(f"함량(ratio) 합계가 50 이상이어야 합니다. 현재 합: {ratio_sum:.3f}")

        # tab - SPF 예측 결과 출력
        with col1_r:
            try:
                if DEBUG_MODE:
                    st.write(edited_df["ratio"].values.reshape(1,-1))

                pred_y = model.predict(edited_df["ratio"].values.reshape(1,-1))

                st.metric("Predicted SPF", pred_y.round(2))

            except Exception as e:
                st.error("예측 결과를 도출 할 수 없습니다. 입력 데이터를 확인해주세요.")

    ##########################################
    # Tab 3: 레시피 최적화 (기존 Tab 2)
    ##########################################
    with tab_3:
        st.markdown("### 레시피 최적화 - 목표 SPF 기반 배합비 역산")

        col2_l, col2_r = st.columns([3,7])

        with col2_l:
            st.markdown("#### 목표 SPF 입력")
            target_spf = st.number_input("1_목표 SPF (50~62)", min_value=50.0, max_value=62.0, value=55.0, step=0.5, key="target_spf_tab3")

            must_use_idx = expander_search_checklist(feature_cols, "2_포함 성분 선택 (선택된 성분은 함량>0으로 예측)", "chk", "searhkw")

            topk = st.number_input("3_레시피 후보 건수를 입력하세요.", min_value=1, value=3, key="topk_tab3")

            run_btn = st.button("레시피 예측 실행", type="primary", key="run_btn_tab3")


        with col2_r:

            if run_btn:
                if X_train is None or feature_cols is None:
                    st.error("학습 데이터/피처 정보를 찾을 수 없습니다.")
                else:
                    with st.spinner("예측 중..."):

                        results = optimize_spf(model, X_train, target_spf, total=100.0, must_use_idx=must_use_idx, n_starts=topk)
                    if not results:
                        st.error("해를 찾지 못했습니다. 목표 값을 조정해보세요.")
                    else:

                        rows = {}
                        preds = []
                        for rank, (loss, x_opt, y_pred, res) in enumerate(results[:int(topk)], start=1):
                            header = f"Rank{rank} (SPF {y_pred:.2f})"
                            preds.append({"Rank": rank, "SPF_PRED": y_pred, "Loss": loss})
                            rows[header] = x_opt

                        out_df = pd.DataFrame({"원료": feature_cols})
                        for k, v in rows.items():
                            out_df[k] = v
                        out_df = out_df.round(5)
                        st.subheader(f"조성 예측 후보군 ({int(topk)}건)")
                        st.dataframe(out_df, use_container_width=True)

                        if DEBUG_MODE:

                            # 예측 요약
                            st.write("예측 요약")
                            st.dataframe(pd.DataFrame(preds).round(6), use_container_width=True)

                        # 다운로드
                        csv = out_df.to_csv(index=False, encoding="utf-8-sig")
                        st.download_button("예측 결과 CSV 다운로드", data=csv, file_name=f"spf_opt_candidates_target_{target_spf:.2f}.csv", mime="text/csv", key="download_result_tab3")

else:
    st.info("모델이 로드되지 않았습니다. 모델 파일 경로를 확인해주세요.")
