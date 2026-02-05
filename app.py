import streamlit as st
import pandas as pd
import google.generativeai as genai
import re
import os
import json
import time
import sqlglot
from datetime import datetime

# ==========================================
# 1. 基础配置 (已适配云端环境)
# ==========================================
st.set_page_config(page_title="Hive SQL Agent V7", layout="wide")

# 注意：Streamlit Cloud 的文件系统是临时的，应用重启后 json 文件会重置。
# 如果需要永久保存多人历史，建议接入云数据库（如 Firestore 或 Google Sheets）。
# 本地运行时，此文件可正常持久化。
HISTORY_FILE = "hive_agent_tasks.json"

# ==========================================
# 2. 原始 UDF 与解析函数
# ==========================================
UDF_KNOWLEDGE = r"""
<UDF_REFERENCE>
### 自定义 Hive/Impala 函数说明 (优先使用)
- **bdpt_hive_udf.change_date_format(date, format)**: 转化日期格式。
- **bdpt_hive_udf.date_diff_gap(start, end, type)**: 计算日期间隔。type='d'(天), 'M'(月), 'y'(年)。
- **bdpt_hive_udf.get_closest_trade_day_in_history(date)**: 获取过去最近的交易日(含当日)。
- **bdpt_hive_udf.is_trade_day(date)**: 判断是否为交易日。
- **bdpt_impala_udf.get_day_delta(date, delta, fmt)**: 日期加减。
</UDF_REFERENCE>
"""

@st.cache_resource
def get_model_list(api_key):
    # 云端通常不需要代理，直接请求
    try:
        genai.configure(api_key=api_key)
        return [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
    except Exception as e:
        return []

def parse_schema_excel(excel_file):
    schema_text = ""
    tables_found = []
    try:
        # 显式指定 engine='openpyxl' 增强兼容性
        xl = pd.read_excel(excel_file, sheet_name=None, header=None, engine='openpyxl')
        for sheet_name, df in xl.items():
            df = df.astype(str)
            t_name, t_desc = None, "暂无描述"
            for r in range(min(5, len(df))):
                row_str = " ".join(df.iloc[r].values).lower()
                if "table_name" in row_str or "表名" in row_str:
                    for col in range(len(df.columns)):
                        val = df.iloc[r, col]
                        if "table_name" in val.lower() or "表名" in val:
                            parts = val.split(":")
                            if len(parts) > 1 and parts[1].strip(): t_name = parts[1].strip()
                            elif col + 1 < len(df.columns): t_name = df.iloc[r, col+1].strip()
                            break
            if not t_name or t_name == 'nan': continue 
            header_row_idx, col_map = -1, {} 
            for r in range(min(10, len(df))):
                row_vals = [v.strip() for v in df.iloc[r].values]
                if "新字段" in row_vals or "字段名" in row_vals:
                    header_row_idx = r
                    for idx, val in enumerate(row_vals):
                        if val in ["新字段", "字段名", "列名"]: col_map['name'] = idx
                        if val in ["中文名", "中文描述", "描述"]: col_map['comment'] = idx
                        if val in ["字段类型", "类型"]: col_map['type'] = idx
                        if val in ["枚举值"]: col_map['enum'] = idx
                        if val in ["备注说明", "备注"]: col_map['note'] = idx
                    break
            if header_row_idx == -1 or 'name' not in col_map: continue
            table_block = f"TABLE_NAME: {t_name}\nTABLE_DESC: {t_desc}\nCOLUMNS:\n"
            for r in range(header_row_idx + 1, len(df)):
                row = df.iloc[r]
                f_name = row[col_map['name']].strip()
                if not f_name or f_name == 'nan': continue
                f_type = row[col_map['type']].strip() if 'type' in col_map else 'string'
                f_comment = row[col_map['comment']].strip() if 'comment' in col_map else ''
                line = f"  - {f_name} ({f_type}): {f_comment}"
                extras = []
                if 'enum' in col_map:
                    val = row[col_map['enum']].strip()
                    if val and val != 'nan': extras.append(f"枚举[{val}]")
                if 'note' in col_map:
                    val = row[col_map['note']].strip()
                    if val and val != 'nan': extras.append(f"备注[{val}]")
                if extras: line += " | " + "; ".join(extras)
                table_block += line + "\n"
            schema_text += table_block + "\n----------------\n"
            tables_found.append(t_name)
    except Exception as e: return "", f"解析出错: {str(e)}"
    return schema_text, f"✅ 成功解析 {len(tables_found)} 张表"

def parse_examples_excel(excel_file):
    try:
        xl = pd.read_excel(excel_file, engine='openpyxl')
        q_col = next((c for c in xl.columns if "需求" in str(c)), None)
        a_col = next((c for c in xl.columns if "SQL" in str(c) or "语句" in str(c)), None)
        text, count = "", 0
        if q_col and a_col:
            for _, row in xl.iterrows():
                if pd.notna(row[q_col]) and pd.notna(row[a_col]):
                    text += f"Question: {row[q_col]}\nSQL: {row[a_col]}\n\n"
                    count += 1
            return text, f"✅ 已载入 {count} 个参考样例"
        return "", "⚠️ 样例文件列名不匹配"
    except Exception as e: return "", f"样例解析出错: {e}"

# ==========================================
# 3. 核心 Agent 流程
# ==========================================
def check_hive_syntax(sql_code):
    try:
        sqlglot.transpile(sql_code, read='hive', write='hive')
        return True, "Syntax OK"
    except Exception as e: return False, str(e)

def run_agent_workflow(user_query, schema_text, example_text, model_name, api_key, context_history=""):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)
    log_container = st.status("🚀 Agent 正在运行 (Step 1-4)...", expanded=True)
    final_sql = ""
    refined_query = f"历史对话参考：\n{context_history}\n\n当前最新指令：\n{user_query}" if context_history else user_query

    try:
        # --- Step 1: 深度分析 ---
        log_container.write("第一步：深度分析需求与底表映射...")
        analysis_prompt = f"""
        你是一个资深数据分析师。请根据【用户需求】和【数据表结构】，进行逻辑拆解。
        【数据表结构】
        {schema_text}
        【用户需求】
        {refined_query}
        请输出以下信息（不要写 SQL，只写分析）：
        1. **核心指标拆解**：列出需求中提到的指标。
        2. **底表来源锁定**：针对每个指标，明确指出它来自哪张表的哪个字段（必须完全匹配数据字典）。
        3. **筛选条件逻辑**：列出需要的 WHERE 条件和 JOIN 逻辑。
        4. **潜在风险**：是否有模糊不清的概念或缺失的表？
        """
        analysis_resp = model.generate_content(analysis_prompt)
        analysis_text = analysis_resp.text
        log_container.write(analysis_text)
        
        if "缺失" in analysis_text or "无法找到" in analysis_text:
             log_container.update(label="⚠️ 分析发现数据缺失", state="error")

        # --- Step 2: 初步 SQL 生成 ---
        log_container.write("第二步：基于分析生成 Hive SQL...")
        gen_prompt = f"""
        基于以下的【分析报告】和【参考样例】，编写 Hive SQL。
        【分析报告】
        {analysis_text}
        【参考样例】
        {example_text}
        【UDF 函数参考 (优先使用)】
        {UDF_KNOWLEDGE}
        【要求】
        1. 仅输出 ```sql 代码块。
        2. 严格遵循分析报告中的表名和字段。
        3. 代码应当格式规范，带有中文注释。
        """
        gen_resp = model.generate_content(gen_prompt)
        raw_output = gen_resp.text
        match = re.search(r"```sql\n(.*?)\n```", raw_output, re.DOTALL)
        current_sql = match.group(1) if match else raw_output
        
        # --- Step 3 & 4: 校验与反思 ---
        max_retries = 3
        attempt = 0
        is_valid = False
        
        while attempt < max_retries:
            log_container.write(f"🔍 第三步 (第 {attempt+1} 次尝试)：SQLGlot 校验...")
            is_valid, error_msg = check_hive_syntax(current_sql)
            
            if is_valid:
                log_container.write("✅校验通过！")
                final_sql = current_sql
                break
            else:
                log_container.write(f"❌校验失败：\n{error_msg}")
                log_container.write("🔄 触发 Step 4：Agent 正在进行反思性修复 (Reflective Fix)...")
                
                fix_prompt = f"""
                AGENT 自我修复模式启动。
                你之前生成的 SQL 代码未能通过校验。
                【严重警告】
                错误可能不仅仅是语法问题，也可能是你最初的【分析报告】中对表或字段的理解有误。
                请务必结合报错信息，重新审视【数据表结构】和你的【原始分析报告】。
                【参考信息】
                1. 真实数据表结构: 
                {schema_text}
                2. 你最初的分析报告: 
                {analysis_text}
                【失败的代码】
                {current_sql}
                【校验失败原因 (sqlglot)】
                {error_msg}
                【任务】
                请分析错误根本原因。如果发现是最初的分析报告有误（例如选错了表或字段），请在修复 SQL 的同时，在思维链中指出分析报告的错误。
                最终仅输出修正后的完整 ```sql 代码块。
                """
                fix_resp = model.generate_content(fix_prompt)
                fix_text = fix_resp.text
                log_container.write(f"Agent 反思过程 (尝试 {attempt+1}):\n{fix_text}")

                match_fix = re.search(r"```sql\n(.*?)\n```", fix_text, re.DOTALL)
                current_sql = match_fix.group(1) if match_fix else fix_text
                attempt += 1
        
        if not is_valid:
            log_container.update(label="⚠️达到最大重试次数，结果可能仍需人工复核", state="error")
            final_sql = current_sql
        else:
            log_container.update(label="🎉生成成功！", state="complete")
            
        return analysis_text, final_sql

    except Exception as e:
        log_container.update(label=f"❌异常: {str(e)}", state="error")
        return "", ""

# ==========================================
# 4. 任务管理逻辑
# ==========================================
def load_tasks():
    # 尝试读取，如果文件不存在（云端重启后）则返回空字典
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f: return json.load(f)
        except: return {}
    return {}

def save_tasks(tasks):
    # 写入文件，但在 Streamlit Cloud 上，这个文件在 App 重启后会消失
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f: json.dump(tasks, f, ensure_ascii=False, indent=4)
    except: pass

# ==========================================
# 5. UI 布局
# ==========================================
if "all_tasks" not in st.session_state: st.session_state.all_tasks = load_tasks()
if "current_tid" not in st.session_state: st.session_state.current_tid = None

# --- 获取 API KEY ---
# 优先从 Streamlit Secrets 获取，如果没有则尝试环境变量，最后 fallback 到用户输入
try:
    DEFAULT_API_KEY = st.secrets["GEMINI_API_KEY"]
except:
    DEFAULT_API_KEY = ""

with st.sidebar:
    st.header("📂 任务与配置")
    
    # 鉴权部分优化
    api_key_input = st.text_input("API Key (为空则尝试使用系统默认)", value="", type="password")
    final_api_key = api_key_input if api_key_input else DEFAULT_API_KEY
    
    if not final_api_key:
        st.warning("⚠️ 未配置 API Key，请在输入框输入或在 Streamlit Secrets 中配置。")

    new_t = st.text_input("新建任务名称")
    if st.button("➕ 创建任务"):
        if new_t:
            tid = str(int(time.time()))
            st.session_state.all_tasks[tid] = {"name": new_t, "history": [], "schema": "", "examples": ""}
            st.session_state.current_tid = tid
            save_tasks(st.session_state.all_tasks)

    st.markdown("---")
    st.subheader("历史任务列表")
    # 增加提示
    if not st.session_state.all_tasks:
        st.caption("暂无任务（注意：云端重启后历史会清空）")
        
    for tid, t_data in st.session_state.all_tasks.items():
        if st.button(f"📄 {t_data['name']}", key=tid, use_container_width=True):
            st.session_state.current_tid = tid

    st.markdown("---")
    up_schema = st.file_uploader("上传数据字典", type=['xlsx'])
    up_example = st.file_uploader("上传需求样例", type=['xlsx'])
    if st.button("🔄 更新本任务知识库") and up_schema:
        s_text, _ = parse_schema_excel(up_schema)
        e_text, _ = parse_examples_excel(up_example) if up_example else ("", "")
        if st.session_state.current_tid:
            st.session_state.all_tasks[st.session_state.current_tid]["schema"] = s_text
            st.session_state.all_tasks[st.session_state.current_tid]["examples"] = e_text
            save_tasks(st.session_state.all_tasks)
            st.success("知识库已绑定至当前任务")

# 主界面
st.title("🧠 Hive SQL Agent V7 (Cloud Edition)")
if not st.session_state.current_tid:
    st.info("👈 请先在左侧创建或选择一个任务")
    st.stop()

curr_task = st.session_state.all_tasks[st.session_state.current_tid]

# 显示对话历史
for chat in curr_task["history"]:
    with st.chat_message("user"): st.write(chat["q"])
    with st.chat_message("assistant"):
        c1, c2 = st.columns(2)
        c1.markdown(f"**分析报告：**\n{chat['a']}")
        c2.code(chat['s'], language="sql")

# 对话输入
if prompt := st.chat_input("在此输入需求或纠错反馈..."):
    if not final_api_key:
        st.error("❌ 无法运行：缺少 API Key")
        st.stop()
        
    # 提取历史 SQL 作为上下文
    hist_ctx = "\n".join([f"问：{c['q']}\nSQL：{c['s']}" for c in curr_task["history"][-2:]])
    
    # 运行原始 Agent 流程 
    analysis, sql = run_agent_workflow(
        prompt, curr_task["schema"], curr_task["examples"], "gemini-2.5-flash", final_api_key, hist_ctx
    )
    
    # 记录并保存
    curr_task["history"].append({"q": prompt, "a": analysis, "s": sql})
    save_tasks(st.session_state.all_tasks)
    st.rerun()