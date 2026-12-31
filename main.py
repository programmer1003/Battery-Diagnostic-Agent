# main.py (前端 Streamlit)： 是医院大厅的接待护士。她负责长得好看、和病人聊天、收病历本。她自己不看病。
# api_main.py (后端 FastAPI)： 是躲在帘子后面的主治医生团队。他们不露面，但掌握着核心医术（TF-GDC 模型）和专家会诊流程（LangGraph 大脑）。
# requests 库： 是连接护士和医生的对讲机。
# Redis 数据库： 是医院的带锁储物柜。病人拿到的 session_id 就是开柜子的手牌号。
import os #当你写下 import os 的时候，你就是在告诉 Python：“我接下来要写的一些代码，超出了你（Python 语言本身）的计算能力范围。
            # 我需要直接和电脑的操作系统（比如 Windows、Mac 或 Linux）打交道，请你帮我把 os 这个工具箱拿过来。
import requests  # 🌟 新增：这是前端和后端“打电话”通讯的神器
import pandas as pd # 它用来读取 CSV、查看表格列，并画上传数据的电压趋势图。
import streamlit as st # 画网页的画笔
from dotenv import load_dotenv # 加载环境变量（隐藏密码用） 用于从 .env 文件读取配置
import json #后面接收 SSE 数据时，要把收到的 JSON 字符串转换成 Python 能使用的数据。
import uuid
import hashlib
import time

# 导入你本地写的网页样式和头像
from htmlTemplates import css, bot_template, user_template # 导入好看的聊天气泡样式
                                                            # css：网页样式
                                                            # bot_template：助手回复的 HTML 模板
                                                            # user_template：用户消息的 HTML 模板

# ==========================================
# 🌟 全局配置：指定后端 API 的“电话号码”
# ==========================================
load_dotenv()
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip('/') #后端 API 的基础地址
# The backend rejects requests without a key listed in its API_KEYS.
API_HEADERS = {"X-API-Key": os.getenv("API_CLIENT_KEY", "")}
# 作用： 告诉前端，后端的 FastAPI 医生住在本地电脑的 8000 房间。以后有事就往这里发消息。


def show_failure(response, message):
    # 请求编号是本次问诊的流水号，方便管理员定位，不替代会话标识。
    st.error(message or '请求失败')
    if response.headers.get('X-Request-ID'):
        st.caption(f"请求编号：{response.headers['X-Request-ID']}")


def new_chat():
    st.session_state.conversation_id = str(uuid.uuid4())
    st.session_state.chat_history = []


def reset_files():
    new_chat()
    for key in ('session_id', 'agent_ready', 'manual_name', 'csv_signature', 'csv_until', 'csv_name',
                'csv_uploader', 'pdf_uploader', 'chemistry'):
        st.session_state.pop(key, None)


def ensure_manual():
    # 第一次就诊时自动领手牌。已经上传过 CSV 的人沿用原来的手牌。
    if st.session_state.agent_ready:
        return True
    with st.spinner('正在准备示例手册...'):
        try:
            response = requests.post(f'{API_BASE_URL}/sessions', headers=API_HEADERS,
                                     data={'session_id': st.session_state.session_id}, timeout=(5, 180))
            body = response.json()
            if body.get('status') != 'success':
                show_failure(response, body.get('message'))
                return False
            st.session_state.session_id = body['session_id']
            st.session_state.agent_ready = True
            return True
        except (requests.RequestException, ValueError, KeyError):
            st.error('无法初始化问诊会话，请稍后重试。')
            return False


def main():
    st.set_page_config(page_title="新能源电池故障智能诊断系统", page_icon="🔋", layout="wide")
    st.write(css, unsafe_allow_html=True) # 把 CSS 样式刷到网页上

    # ==========================================
    # 🌟 状态管理 (Session State)：用来记住暗号和聊天记录
    # ==========================================
    # 知识点 st.session_state： 网页每次点击按钮都会刷新重置。用这个东西，可以让网页像人的记忆一样，记住之前发生过的事（比如存下后端发来的暗号）
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [] # 拿个小本本记录聊天记录
    if "session_id" not in st.session_state:
        st.session_state.session_id = None  # 极其重要：用来装后端的暗号
    if "agent_ready" not in st.session_state:
        st.session_state.agent_ready = False  # 记录大脑是否组装完毕
    # 多轮对话的标识：后端用它作为 LangGraph thread_id 和 Redis 会话锁的键。
    # 同一个 session（同一份 CSV 和手册）下可以开多个对话，互不串记忆。
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = str(uuid.uuid4())

        # session_id 对应本轮使用的资料，未上传文件时使用内置手册
        # conversation_id  	区分同一份数据下的不同聊天
    # ==========================================
    # 侧边栏：上传区
    # ==========================================
    with st.sidebar:
        st.title("🔋 诊断控制台")
        st.markdown("---")
        st.button('清空资料并重新开始', on_click=reset_files)

        # -----------------------------------
        # 1. 上传 CSV 并获取暗号
        # -----------------------------------
        st.subheader("时序数据（可选）")
        # 电芯体系决定欠压/过压阈值（NCM 2.8/4.25 V，LFP 2.5/3.65 V）；选“自动推断”时后端按中位电压判断。
        chemistry_label = st.selectbox(
            "电芯体系",
            ["自动推断", "NCM（三元锂）", "LFP（磷酸铁锂）"],
            key='chemistry',
        )
        chemistry = {"NCM（三元锂）": "NCM", "LFP（磷酸铁锂）": "LFP"}.get(chemistry_label)
        csv_file = st.file_uploader("上传电池时序数据", type=['csv'], key="csv_uploader")
        # 聊天也会触发页面重新执行，同一份文件不必反复提交。
        signature = (hashlib.sha256(csv_file.getbuffer()).hexdigest(), chemistry) if csv_file is not None else None
        changed = signature != st.session_state.get('csv_signature')
        resend = csv_file is not None and not changed and st.button('重新上传当前 CSV')
        if csv_file is not None and (changed or resend):
            with st.spinner('正在校验时序数据...'):
                try:
                    # 🌟 核心动作：前端用 requests 把文件发给后端接口
                    files = {"file": (csv_file.name, csv_file.getvalue(), "text/csv")}
                    form = {'chemistry': chemistry, 'session_id': st.session_state.session_id}
                    response = requests.post(f"{API_BASE_URL}/upload_csv", files=files, data=form, headers=API_HEADERS,
                                             timeout=(5, 60))
                    res_json = response.json()

                    if res_json.get("status") == "success":
                        if changed and st.session_state.get('csv_signature'):
                            new_chat()
                        st.session_state.session_id = res_json['session_id']
                        st.session_state.csv_signature = signature
                        st.session_state.csv_name = csv_file.name
                        st.session_state.csv_until = time.time() + res_json.get('ttl_seconds', 3600)
                        st.success(f"✅ {res_json.get('message')}")

                        # 顺手在前端画个图给用户看
                        csv_file.seek(0) # seek(0) 就是强制把阅读指针“拨回第 0 字节（文件的最开头）”。就像读完一本书后，重新翻回第一页，准备再读一遍。
                        df = pd.read_csv(csv_file)

                        # 1. 找出所有带有 'volt' 的列（不再只拿第一个了）
                        volt_cols = [col for col in df.columns if 'volt' in col.lower()]

                        if volt_cols:
                            # 2. 尝试寻找时间列，如果有，就把它设置为 X 轴
                            time_col = next(
                                (col for col in df.columns if 'time' in col.lower() or 'date' in col.lower()), None)
                            if time_col:
                                df.set_index(time_col, inplace=True)

                            # 3. 防卡死机制：如果数据太长，只取最后 1000 行展示近期趋势
                            plot_data = df[volt_cols].tail(1000) if len(df) > 1000 else df[volt_cols]

                            # 4. 渲染多重折线图
                            st.line_chart(plot_data)
                    else:
                        show_failure(response, res_json.get('message'))
                except (requests.RequestException, ValueError, KeyError):
                    st.error('时序数据提交或预览失败，请检查文件和服务状态。')
        if st.session_state.get('csv_name'):
            label = '上次上传（已过期）' if time.time() >= st.session_state.csv_until else '上次上传'
            st.caption(f'{label}：{st.session_state.csv_name}')

        # -----------------------------------
        # 2. 上传 PDF 并编译图谱大脑
        # -----------------------------------
        st.markdown("---")
        st.subheader('自定义手册（可选）')
        pdf_file = st.file_uploader("上传单本规格书或维修手册", type=['pdf'], key='pdf_uploader')

        if st.button('使用这份手册', disabled=pdf_file is None):
            if pdf_file is None:
                st.warning("请先上传一本 PDF 手册！")
            else:
                with st.spinner('正在建立手册索引...'):
                    try: # 通过HTTP开始上传
                        files = {"file": (pdf_file.name, pdf_file.getvalue(), "application/pdf")}
                        data = {"session_id": st.session_state.session_id}
                        response = requests.post(f"{API_BASE_URL}/build_agent", files=files, data=data, headers=API_HEADERS,
                                                 timeout=(5, 300))
                        res_json = response.json()

                        if res_json.get("status") == "success":
                            new_chat()
                            st.session_state.session_id = res_json['session_id']
                            st.session_state.manual_name = pdf_file.name
                            st.session_state.agent_ready = True
                            st.success('自定义手册已生效。')
                        else:
                            show_failure(response, res_json.get('message'))
                    except Exception as e:
                        st.error("无法连接到后端服务器！")

    # ==========================================
    # 主界面：智能对话区
    # ==========================================
    header_col, new_chat_col = st.columns([5, 1]) # 横向分成两列，比例是 5:1
    with header_col:
        st.header("⚡ 新能源电池智能故障诊断系统")
    with new_chat_col:
        # 换一个 conversation_id 即开始新对话；CSV 和手册（session_id）保持不变。
        if st.button("🆕 新对话", help="清空当前对话记忆，数据和手册保留"):
            new_chat()
            st.rerun()
    if st.session_state.get('manual_name'):
        st.caption(f'当前手册：{st.session_state.manual_name}')
    else:
        st.caption('当前使用内置示例手册。故障码和阈值仅供演示，实际维修以对应车型的厂商资料为准。')
    st.markdown("---")

    # 渲染历史聊天记录
    # 作用： 网页每次点击都会刷新，为了不让客人觉得“我刚说的话你怎么忘了”，护士每次都会先把小本本（chat_history）里的历史对话重新画在屏幕上。
    for q, a in st.session_state.chat_history:
        st.write(user_template.replace("{{MSG}}", q), unsafe_allow_html=True)
        st.write(bot_template.replace("{{MSG}}", a), unsafe_allow_html=True)

    # 用户输入框
    user_question = st.chat_input("请输入电池异常描述、特定故障码或综合诊断需求...")

    # 普通问诊不用先交化验单。只有要求分析时序数据时，Planner 才判断是否缺 CSV。
    if user_question:
        if csv_file is not None and signature != st.session_state.get('csv_signature'):
            st.warning('新 CSV 未生效，请修正或移除该文件后再提问。')
            return
        if ensure_manual():
            # 1. 立即把用户的问题显示在屏幕上
            st.write(user_template.replace("{{MSG}}", user_question), unsafe_allow_html=True)

            with st.spinner("后端大模型多步推理中，请稍候..."):
                try:
                    # 🌟 核心动作：带上问题和暗号，向后端发起 POST 请求
                    payload = {
                        "query": user_question,
                        "session_id": st.session_state.session_id,
                        "conversation_id": st.session_state.conversation_id,
                    }
                    with requests.post(f"{API_BASE_URL}/diagnose_stream", json=payload, stream=True, headers=API_HEADERS) as response:
                        # 404/409/503 在开始流式之前返回，是普通 JSON 而不是 SSE。
                        if response.status_code != 200:
                            try:
                                message = response.json().get('message', '请求失败')
                            except ValueError:
                                message = '请求失败'
                            show_failure(response, f"后端返回 {response.status_code}：{message}")
                            return
                        # 给护士准备两个小黑板：一个写进度，一个写字
                        status_container = st.empty()
                        text_container = st.empty()
                        full_answer = ""
                        completed = False

                        # 竖起耳朵听后端像流水一样传来的数据
                        for line in response.iter_lines():
                            if line:
                                decoded_line = line.decode('utf-8')
                                if decoded_line.startswith("data: "):
                                    data_str = decoded_line[6:]
                                    data_json = json.loads(data_str)

                                    # 流式过程中的错误（如会话被占用、存储故障）
                                    if data_json["type"] == "error":
                                        status_container.empty()
                                        show_failure(response, data_json['content'])
                                        return
                                    if data_json['type'] == 'done':
                                        completed = True
                                        break

                                    # 如果是状态汇报（每个 Agent 一条）
                                    if data_json["type"] == "status":
                                        status_container.info(data_json["content"])

                                    # 如果是正文打字
                                    elif data_json["type"] == "token":
                                        status_container.empty()  # 擦掉状态条
                                        full_answer += data_json["content"]
                                        # 结合你的 bot_template，动态刷新内容
                                        text_container.write(bot_template.replace("{{MSG}}", full_answer + "▌"),
                                                             unsafe_allow_html=True)

                        if not completed:
                            show_failure(response, '诊断连接中断，结果不完整')
                            return
                        # 彻底接收完毕，去掉闪烁的光标 ▌
                        text_container.write(bot_template.replace("{{MSG}}", full_answer), unsafe_allow_html=True)

                        # 把最终对话存入小本本历史记录
                        st.session_state.chat_history.append((user_question, full_answer))

                except Exception:
                    st.error('诊断连接异常，请稍后重试。')


if __name__ == '__main__':
    main()
