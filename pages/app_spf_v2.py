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

APP_TITLE = "SPF AI Simulator - 원료기준"

TEMPLATE_INPUT = "template_피부연구팀_INPUT_원료_SPF57.csv"

PATH_MODEL_1 = "model_spf_ingredient_all_108x215.pkl"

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
                    st.error("❌ 이메일 또는 비밀번호가 올바르지 않습니다.")
            else:
                st.warning("⚠️ 이메일과 비밀번호를 모두 입력해주세요.")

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
# 2) 최적화 함수들
# =====================================
EPSILON = 0.00001  # must-use 원료 하한 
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



def update_checklist(index, key_check):
    """체크박스 상태 변경 시, st.session_state.all_checklist_state 업데이트하는 콜백 함수"""
    # 체크박스의 새로운 상태는 st.session_state[f"{key_check}_{index}"]에 저장되어 있음
    st.session_state.all_checklist_state2[index] = st.session_state[f"{key_check}_{index}"]

# 검색기능
def expander_search_checklist(ingredients, expander_name, key_check, key_search):
    # 1. 모든 항목의 체크 상태를 저장할 전역 상태 초기화
    if "all_checklist_state2" not in st.session_state:
        # ingredients 길이만큼 False로 초기화
        st.session_state.all_checklist_state2 = [False] * len(ingredients)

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
                value=st.session_state.all_checklist_state2[i], # 저장된 값 사용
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
    st.info("**원료 기준** 분석")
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
st.caption("1) 원료 함량 입력 → SPF 예측 결과와, 2) 목표 SPF값 입력 → 원료 비율을 예측하는 AI Simulator입니다.")

# =====================================
# LOAD MODEL
# =====================================
try:
    model, feature_cols, X_train, df, yname = load_model(PATH_MODEL_1)
    # st.success("모델 로드 성공")
    st.session_state["model_loaded"] = True
    st.session_state["model"] = model
    st.session_state["feature_cols"] = feature_cols
    st.session_state["X_train"] = X_train
    st.session_state["df"] = df
except Exception as e:
    st.error(f"모델 로드 실패: {e}")
    st.session_state["model_loaded"] = False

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

    tab_1, tab_2 = st.tabs(["SPF 예측 (원료 입력)", "레시피 시뮬레이터 (목표 SPF 입력)"])

    ##########################################
    # 1. "SPF Estimator"
    ##########################################
    with tab_1:

        col1_l, col1_r = st.columns([5, 5])

        with col1_l:
            st.subheader("원료 배합비 입력")
            toggle_on_csv = st.toggle("CSV 파일 업로드")
            edited_df = None
            upload_ok = False
            valid_ratio_numeric = False
            ratio_sum = None
            df_to_edit = pd.read_csv(TEMPLATE_INPUT) # 템플릿 파일 로드

            # 입력방법1: CSV 업로드
            if toggle_on_csv:
                # 템플릿 다운로드
                csv_template = df_to_edit.iloc[:,:2].to_csv(index=False, encoding="utf-8-sig")
                # csv_template = csv_template.iloc[:,:2]
                st.download_button("CSV 템플릿 다운로드하기", data=csv_template, file_name=f"template_input_spf.csv", mime="text/csv")

                uploaded = st.file_uploader("CSV를 업로드하세요", type=["csv"])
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
                        )

                        # 제어: 수치형
                        ratio_numeric = pd.to_numeric(edited_df["ratio"], errors="coerce")
                        if ratio_numeric.isna().any():
                            st.error("ratio 컬럼은 숫자만 입력할 수 있습니다.")
                            upload_ok = False
                        else:
                            edited_df["ratio"] = ratio_numeric
                            valid_ratio_numeric = True
                            # st.dataframe(edited_df)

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

            # btn_pred_y = st.button(
            #     "SFP 예측",
            #     disabled=not (upload_ok and edited_df is not None and valid_ratio_numeric and ratio_sum is not None and ratio_sum >= 50),
            # )

        # tab - SPF 예측 결과 출력
        with col1_r:
            # if btn_pred_y:
            try:
                if DEBUG_MODE:
                    st.write(edited_df["ratio"].values.reshape(1,-1))
                
                pred_y = model.predict(edited_df["ratio"].values.reshape(1,-1))
                
                st.metric("Predicted SPF", pred_y.round(2))

            except Exception as e:
                st.error("예측 결과를 도출 할 수 없습니다. 입력 데이터를 확인해주세요.")

    ##########################################
    # 2. "Recipe Simulator"
    ##########################################
    with tab_2:

        col2_l, col2_r = st.columns([3,7])

        with col2_l:
            st.markdown("### 목표 SPF 입력")
            target_spf = st.number_input("1_목표 SPF (50~62)", min_value=50.0, max_value=62.0, value=55.0, step=0.5)

            # must_use_idx = []
            # if feature_cols is not None:
            #     with st.expander("2_포함 원료 선택 (선택된 원료는 함량>0으로 예측)", expanded=False):
            #         for i, name in enumerate(feature_cols):
            #             if st.checkbox(name, key=f"must_{i}"):
            #                 must_use_idx.append(i)

            must_use_idx = expander_search_checklist(feature_cols, "2_포함 원료 선택 (선택된 원료는 함량>0으로 예측)", "chk0", "searhkw0")


            topk = st.number_input("3_레시피 후보 건수를 입력하세요.", min_value=1, value=3)

            # n_starts = st.slider("랜덤 시작점 수", min_value=4, max_value=32, value=12, step=2, help="여러 초기값에서 반복 시도하여 더 나은 해를 찾습니다.")
            run_btn = st.button("레시피 예측 실행", type="primary")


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
                        # st.success(f"Top {int(topk)} 후보")
                        st.subheader(f"조성 예측 후보군 ({int(topk)}건)")
                        st.dataframe(out_df, use_container_width=True)

                        if DEBUG_MODE:

                            # 예측 요약
                            st.write("예측 요약")
                            st.dataframe(pd.DataFrame(preds).round(6), use_container_width=True)

                        # 다운로드
                        csv = out_df.to_csv(index=False, encoding="utf-8-sig")
                        st.download_button("예측 결과 CSV 다운로드", data=csv, file_name=f"spf_opt_candidates_target_{target_spf:.2f}.csv", mime="text/csv")

else:
    st.info("모델이 로드되지 않았습니다. 모델 파일 경로를 확인해주세요.")
