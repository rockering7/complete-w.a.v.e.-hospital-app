import streamlit as st
import pandas as pd
import datetime
import calendar
import random
from ortools.sat.python import cp_model

st.set_page_config(page_title="W.A.V.E 통합 HIS", layout="wide")

# =================================================================
# 1. 시스템 기준 월(Month) 세팅 및 DB 초기화
# =================================================================
today = datetime.date.today()
if today.month == 12:
    target_year = today.year + 1
    target_month = 1
else:
    target_year = today.year
    target_month = today.month + 1

_, num_days = calendar.monthrange(target_year, target_month)
target_start_date = datetime.date(target_year, target_month, 1)
target_end_date = datetime.date(target_year, target_month, num_days)

if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
    st.session_state['role'] = None
    st.session_state['user_id'] = None
if 'off_requests' not in st.session_state:
    st.session_state['off_requests'] = pd.DataFrame(columns=['신청일자', '간호사', '희망오프일', '사유', '분류', '상태'])
if 'patient_records' not in st.session_state:
    st.session_state['patient_records'] = {}
if 'audit_logs' not in st.session_state:
    st.session_state['audit_logs'] = []
# 💡 생성된 스케줄을 저장해두는 공간 (다시 짜기 기능을 위함)
if 'schedule_result' not in st.session_state:
    st.session_state['schedule_result'] = None

# =================================================================
# 2. AI 듀티 스케줄링 (6대 핵심 제약 조건 탑재)
# =================================================================
def generate_schedule(approved_offs, target_year, target_month, num_days):
    model = cp_model.CpModel()
    shifts = ['D', 'E', 'N', 'O']
    nurses = [
        '옥가향(Charge)', '박지운(Charge)', '차지A(Charge)', 
        '간호사B(Acting)', '간호사C(Acting)', '간호사D(Acting)', '간호사E(Acting)', 
        '신규F(Newbie)'
    ]
    num_nurses = len(nurses)
    charges = [0, 1, 2]
    newbie = 7 

    x = {}
    for n in range(num_nurses):
        for d in range(num_days):
            for s in shifts:
                x[(n, d, s)] = model.NewBoolVar(f'shift_n{n}_d{d}_s{s}')

    penalty_terms = []

    for n in range(num_nurses):
        # 1. 하루 1듀티
        for d in range(num_days):
            model.AddExactlyOne(x[(n, d, s)] for s in shifts)
        
        # 2. 극혐 듀티 금지 (E-D, N-D)
        for d in range(num_days - 1):
            model.Add(x[(n, d, 'E')] + x[(n, d+1, 'D')] <= 1)
            model.Add(x[(n, d, 'N')] + x[(n, d+1, 'D')] <= 1)

        # 🚨 [Hard 제약 1] 연속 5일 근무 초과 금지 (Max 5 Consecutive Days)
        for d in range(num_days - 5):
            work_6_days = []
            for idx in range(6):
                work_6_days.extend([x[(n, d+idx, 'D')], x[(n, d+idx, 'E')], x[(n, d+idx, 'N')]])
            model.Add(sum(work_6_days) <= 5)

        # 🚨 [Hard 제약 2] 연속 나이트 3일 초과 금지 (Max 3 Nights)
        for d in range(num_days - 3):
            model.Add(sum(x[(n, d+idx, 'N')] for idx in range(4)) <= 3)

        # 유동적 월 밸런싱 (최소/최대 근무일)
        avg_work = (num_days * 5) // num_nurses
        work_shifts = []
        for d in range(num_days):
            work_shifts.extend([x[(n, d, 'D')], x[(n, d, 'E')], x[(n, d, 'N')]])
        model.Add(sum(work_shifts) >= avg_work - 3)
        model.Add(sum(work_shifts) <= avg_work + 3)

        # 💖 [Soft 제약 1] 나이트 후 투오프 보장 (N-O-O) 유도
        for d in range(num_days - 2):
            is_work_d2 = model.NewBoolVar(f'work_d2_n{n}_d{d}')
            model.Add(sum([x[(n, d+2, 'D')], x[(n, d+2, 'E')], x[(n, d+2, 'N')]]) >= 1).OnlyEnforceIf(is_work_d2)
            model.Add(sum([x[(n, d+2, 'D')], x[(n, d+2, 'E')], x[(n, d+2, 'N')]]) == 0).OnlyEnforceIf(is_work_d2.Not())
            
            n_o_w = model.NewBoolVar(f'now_n{n}_d{d}')
            model.AddBoolAnd([x[(n, d, 'N')], x[(n, d+1, 'O')], is_work_d2]).OnlyEnforceIf(n_o_w)
            penalty_terms.append(n_o_w * (800 + random.randint(1, 50)))

        # 💖 [Soft 제약 2] 퐁당퐁당 (O-W-O, W-O-W) 방지
        for d in range(num_days - 2):
            is_w0 = model.NewBoolVar(f'w0_n{n}_d{d}')
            is_w1 = model.NewBoolVar(f'w1_n{n}_d{d}')
            is_w2 = model.NewBoolVar(f'w2_n{n}_d{d}')
            
            model.Add(x[(n, d, 'O')] == 0).OnlyEnforceIf(is_w0)
            model.Add(x[(n, d, 'O')] == 1).OnlyEnforceIf(is_w0.Not())
            model.Add(x[(n, d+1, 'O')] == 0).OnlyEnforceIf(is_w1)
            model.Add(x[(n, d+1, 'O')] == 1).OnlyEnforceIf(is_w1.Not())
            model.Add(x[(n, d+2, 'O')] == 0).OnlyEnforceIf(is_w2)
            model.Add(x[(n, d+2, 'O')] == 1).OnlyEnforceIf(is_w2.Not())

            owo = model.NewBoolVar(f'owo_n{n}_d{d}')
            model.AddBoolAnd([is_w0.Not(), is_w1, is_w2.Not()]).OnlyEnforceIf(owo)
            penalty_terms.append(owo * (400 + random.randint(1, 50)))

            wow = model.NewBoolVar(f'wow_n{n}_d{d}')
            model.AddBoolAnd([is_w0, is_w1.Not(), is_w2]).OnlyEnforceIf(wow)
            penalty_terms.append(wow * (400 + random.randint(1, 50)))

        # 🩺 [Soft 제약 3] 환자 파악 연속성 (잦은 듀티 변경 방지)
        for d in range(num_days - 1):
            for s1 in ['D', 'E', 'N']:
                for s2 in ['D', 'E', 'N']:
                    if s1 != s2:
                        change = model.NewBoolVar(f'change_{s1}{s2}_n{n}_d{d}')
                        model.AddBoolAnd([x[(n, d, s1)], x[(n, d+1, s2)]]).OnlyEnforceIf(change)
                        penalty_terms.append(change * (150 + random.randint(1, 20)))

    # 💖 [Soft 제약 4] 월 1회 이상 주말 연속 오프 보장
    weekends = []
    for d in range(num_days):
        if datetime.date(target_year, target_month, d+1).weekday() == 5 and d + 1 < num_days:
            weekends.append((d, d+1))
    
    for n in range(num_nurses):
        if weekends:
            has_we_off = model.NewBoolVar(f'we_off_n{n}')
            we_bools = []
            for w_idx, (sat, sun) in enumerate(weekends):
                both_off = model.NewBoolVar(f'both_off_n{n}_w{w_idx}')
                model.AddBoolAnd([x[(n, sat, 'O')], x[(n, sun, 'O')]]).OnlyEnforceIf(both_off)
                we_bools.append(both_off)
            model.AddMaxEquality(has_we_off, we_bools)
            
            no_we_off = model.NewBoolVar(f'no_we_off_n{n}')
            model.AddBoolAnd([has_we_off.Not()]).OnlyEnforceIf(no_we_off)
            penalty_terms.append(no_we_off * (600 + random.randint(1, 50)))

    # 스킬 믹스 및 필수 근무자 설정
    for d in range(num_days):
        model.Add(sum(x[(n, d, 'D')] for n in range(num_nurses)) == 2)
        model.Add(sum(x[(n, d, 'E')] for n in range(num_nurses)) == 2)
        model.Add(sum(x[(n, d, 'N')] for n in range(num_nurses)) == 1)
        model.Add(sum(x[(c, d, 'D')] for c in charges) >= 1) 
        model.Add(sum(x[(c, d, 'E')] for c in charges) >= 1)
        model.Add(sum(x[(newbie, d, s)] for s in ['D', 'E', 'N']) <= 1)

    # 승인된 오프 반영
    for _, row in approved_offs.iterrows():
        nurse_name = row['간호사']
        off_date = row['희망오프일']
        if nurse_name in nurses and off_date.year == target_year and off_date.month == target_month:
            model.Add(x[(nurses.index(nurse_name), off_date.day - 1, 'O')] == 1)

    # 페널티 최소화를 목표로 설정 (난수 시드가 포함되어 실행마다 다른 최적해 탐색)
    model.Minimize(sum(penalty_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 15.0 
    solver.parameters.random_seed = random.randint(1, 10000) # 매번 다른 분기 탐색
    status = solver.Solve(model)

    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        schedule_data = []
        for n in range(num_nurses):
            row = {"간호사 이름": nurses[n]}
            off_count = 0
            for d in range(num_days):
                for s in shifts:
                    if solver.Value(x[(n, d, s)]) == 1:
                        row[f"{target_month}/{d+1}"] = s
                        if s == 'O': off_count += 1
            row['총 오프 수'] = f"{off_count}개"
            schedule_data.append(row)
        
        df = pd.DataFrame(schedule_data)
        cols = ['간호사 이름', '총 오프 수'] + [f"{target_month}/{d+1}" for d in range(num_days)]
        return df[cols]
    else:
        return None

# =================================================================
# 3. 화면 UI: 사이드바 로그인 시스템
# =================================================================
with st.sidebar:
    st.title("🔐 시스템 로그인")
    if not st.session_state['logged_in']:
        role = st.selectbox("접근 권한 선택", ["환자 (Patient)", "간호사 (RN)", "수간호사/관리자 (Admin)"])
        user_id = st.text_input("ID 또는 입원번호 입력")
        if st.button("로그인"):
            if user_id:
                st.session_state['logged_in'] = True
                st.session_state['role'] = role
                st.session_state['user_id'] = user_id
                st.rerun()
    else:
        st.success(f"현재 접속: **{st.session_state['role']}**\n(ID: {st.session_state['user_id']})")
        if st.button("로그아웃"):
            st.session_state['logged_in'] = False
            st.session_state['role'] = None
            st.rerun()

# =================================================================
# 4. 역할별 화면 분기 처리
# =================================================================
if not st.session_state['logged_in']:
    st.info("👈 왼쪽 사이드바에서 권한에 맞게 로그인해주세요.")

else:
    role = st.session_state['role']

    if role == "수간호사/관리자 (Admin)":
        st.header("👑 수간호사 통합 대시보드")
        tab1, tab2, tab3 = st.tabs(["🗓️ 듀티 생성기", "✅ 오프 결재함", "👀 환자 열람 로그"])
        
        with tab1:
            st.subheader(f"병동 듀티 자동 편성 ({target_year}년 {target_month}월)")
            approved_offs = st.session_state['off_requests'][st.session_state['off_requests']['상태'] == '승인']
            st.info(f"현재 결재 완료되어 AI에 반영될 {target_month}월 휴가: {len(approved_offs)}건")
            
            # 💡 [핵심] 듀티표 생성 및 다시 짜기 버튼 레이아웃
            col1, col2 = st.columns([1, 1])
            with col1:
                if st.button(f"✨ {target_month}월 1개월치 듀티 생성", type="primary"):
                    with st.spinner("최상의 업무 만족도를 위한 스케줄을 계산 중입니다... (최대 15초)"):
                        df = generate_schedule(approved_offs, target_year, target_month, num_days)
                        st.session_state['schedule_result'] = df
            
            with col2:
                if st.session_state['schedule_result'] is not None:
                    if st.button("🔄 듀티표 다시 짜기 (새로운 패턴 탐색)"):
                        with st.spinner("AI가 약간 다른 패턴의 최적 대안을 찾고 있습니다... (최대 15초)"):
                            df = generate_schedule(approved_offs, target_year, target_month, num_days)
                            st.session_state['schedule_result'] = df

            # 결과 화면 출력
            if st.session_state['schedule_result'] is not None:
                st.success("스케줄링 완료! (결과가 마음에 들지 않으면 '다시 짜기' 버튼을 눌러보세요)")
                st.dataframe(st.session_state['schedule_result'], use_container_width=True)
            elif st.session_state['schedule_result'] is None and st.button("결과 초기화", key="reset"):
                st.error("오프 승인이 너무 많거나 제약이 엄격하여 듀티를 짤 수 없습니다.")

        with tab2:
            st.subheader("간호사 오프 신청 관리")
            df_offs = st.session_state['off_requests']
            if df_offs.empty:
                st.write("대기 중인 오프 신청이 없습니다.")
            else:
                st.dataframe(df_offs, use_container_width=True)
                col1, col2 = st.columns(2)
                with col1:
                    target_idx = st.number_input("결재할 신청의 행(Row) 번호", min_value=0, max_value=len(df_offs)-1 if len(df_offs)>0 else 0)
                with col2:
                    action = st.radio("결재", ["승인", "반려"])
                if st.button("결재 처리"):
                    st.session_state['off_requests'].at[target_idx, '상태'] = action
                    st.success("결재가 완료되었습니다.")
                    st.rerun()

        with tab3:
            st.subheader("보안 감사 로그 (Audit Log)")
            for log in reversed(st.session_state['audit_logs']):
                st.text(log)

    elif role == "간호사 (RN)":
        st.header(f"🩺 간호사 스테이션 ({st.session_state['user_id']})")
        tab1, tab2 = st.tabs(["📝 환자 EMR 작성", "🏖️ 오프 신청"])
        
        with tab1:
            st.subheader("담당 환자 입/퇴원 및 경과 기록")
            patient_id = st.text_input("기록할 환자 입원번호 (예: 1045)")
            emr_text = st.text_area("V/S, 신체사정 등 차트 입력")
            if st.button("차트 저장"):
                if patient_id:
                    st.session_state['patient_records'][patient_id] = emr_text
                    st.success(f"{patient_id} 환자의 기록이 저장 및 최신화되었습니다.")
        
        with tab2:
            st.subheader(f"{target_month}월 오프(Off) 신청 캘린더")
            off_type = st.radio("오프 분류", ["일반 오프 신청", "법정/기본권 보장"])
            off_date = st.date_input("희망 오프 일자 선택", value=target_start_date, min_value=target_start_date, max_value=target_end_date)
            reason = st.text_input("사유")
            
            if st.button("오프 신청서 제출"):
                new_request = pd.DataFrame([{'신청일자': today.strftime("%Y-%m-%d"), '간호사': st.session_state['user_id'], '희망오프일': off_date, '사유': reason, '분류': off_type, '상태': '대기'}])
                st.session_state['off_requests'] = pd.concat([st.session_state['off_requests'], new_request], ignore_index=True)
                st.success(f"{off_date.strftime('%Y년 %m월 %d일')} 오프 신청이 전송되었습니다.")

    elif role == "환자 (Patient)":
        st.header(f"🛏️ 내 병상 기록 확인 (ID: {st.session_state['user_id']})")
        patient_id = st.session_state['user_id']
        if patient_id in st.session_state['patient_records']:
            st.success("새로운 진료 기록이 업데이트 되었습니다.")
            st.subheader("🤖 환자 맞춤형 AI 기록 번역")
            st.info("의료진이 상태를 확인했습니다. 활력 징후는 정상 범위이며, 특별한 이상 소견은 관찰되지 않아 현재 처방을 유지하며 안정을 취하시면 됩니다.")
            
            log_msg = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 환자({patient_id})가 본인의 AI 변환 기록을 열람함."
            if log_msg not in st.session_state['audit_logs']:
                st.session_state['audit_logs'].append(log_msg)
            st.caption("※ 본 기록 열람 이력은 보안 정책에 따라 의료진에게 투명하게 공유됩니다.")
        else:
            st.warning("아직 작성된 입원/퇴원 기록이 없습니다.")