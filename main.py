import streamlit as st

# 페이지 정의 (파일명과 독립적으로 표시 이름 설정)
pg_ingredient = st.Page("app_spf.py", title="성분기준 SPF Simulator")
pg_material = st.Page("pages/app_spf_v2.py", title="원료기준 SPF Simulator")

# 네비게이션 설정
pg = st.navigation([pg_ingredient, pg_material])

# 페이지 실행
pg.run()
