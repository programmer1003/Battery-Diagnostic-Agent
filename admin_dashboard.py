"""Local, read-only operator console. Only the API has database access."""
import os
from uuid import UUID

import pandas as pd
import altair as alt
import requests
import streamlit as st
from dotenv import load_dotenv

from observability.logging_config import AGENTS, RISKS, TIMINGS, MODULES
from observability.request_context import ERRORS

load_dotenv()
BASE = os.getenv('API_BASE_URL', 'http://127.0.0.1:8000').rstrip('/')
PAGES = ['运行概览', 'Agent 分析', '检索性能', '请求轨迹', '异常记录']
STAGES = ['故障码定位', '向量检索', 'BM25', '候选合并', '重排', '证据筛选', '检索总计']
PAGE_SIZE = 20


def fetch(path, login_key=None, **params):
    try:
        response = requests.get(BASE + path, params=params, timeout=(3, 12), allow_redirects=False,
                                headers={'X-Monitor-Key': login_key or st.session_state.monitor_key})
        body = response.json()
        if response.status_code == 200 or (path == '/health' and 'checks' in body):
            return body
        messages = {'MONITOR_DISABLED': '后端尚未配置独立的管理员密钥', 'AUTH_FAILED': '管理员密钥无效',
                    'TRACE_NOT_FOUND': '未找到该请求，记录可能还在写入队列中'}
        st.error(messages.get(body.get('error_code'), '监控服务不可用'))
    except (requests.RequestException, ValueError):
        st.error('无法连接监控接口')
    st.stop()


def percent(n, total):
    return f'{100*n/total:.1f}%' if total else '—'


def ms(value):
    return f'{value:,.1f} ms' if value is not None else '—'


def metrics(*pairs):
    for col, (label, value) in zip(st.columns(len(pairs)), pairs):
        col.metric(label, value)


def overview(data):
    t = data['totals']
    metrics(('今日诊断（北京时间）', t['today']), ('所选时段诊断', t['requests']),
            ('成功率', percent(t['success'], t['requests'])), ('失败率', percent(t['failed'], t['requests'])),
            ('失败', t['failed']), ('连接中断', t['disconnected']))
    st.subheader('成功请求耗时')
    metrics(*[(f'端到端 P{p}', ms(t[f'p{p}_ms'])) for p in (50, 95, 99)])
    metrics(('图执行 P50', ms(t['p50_graph_ms'])), ('首状态 P50', ms(t['p50_first_status_ms'])),
            ('首段正文 P50', ms(t['p50_first_token_ms'])))
    st.subheader('模型消耗')
    metrics(('输入 Token', t['input_tokens']), ('输出 Token', t['output_tokens']),
            ('总 Token', t['total_tokens']), ('估算费用（元）', t.get('estimated_cny', '未配置单价')))
    health = fetch('/health')
    st.subheader('服务状态')
    for col, (name, state) in zip(st.columns(len(health['checks'])), health['checks'].items()):
        col.badge(name, color='green' if state == 'ok' else 'red')
    metrics(('工作流缓存', health['config']['workflow_cache']), ('命中率', percent(t['hits'], t['lookups'])),
            ('待写入', data['writer']['pending']), ('写入失败', data['writer']['failed']))
    st.caption(f"本进程丢弃记录：轨迹 {data['writer']['dropped']} · 日志 {data['writer']['logs_dropped']}"
               f" · 日志文件写入失败 {data['writer'].get('logs_failed', 0)} 次")


def agents(data):
    if not data['agents']:
        st.info('暂无节点记录')
        return
    t = data['totals']
    rows = {row['agent']: row for row in data['agents']}
    review, analyst = rows.get('reviewer', {}), rows.get('data_analyst', {})
    metrics(('审核驳回率', percent(review.get('rejected', 0), review.get('executions', 0)-review.get('skipped', 0))),
            ('补检请求占比', percent(t['supplemented'], t['requests'])),
            ('数据分析调用率', percent(analyst.get('executions', 0)-analyst.get('skipped', 0), t['requests'])),
            ('平均驳回次数', round(t['avg_rejections'], 2) if t['avg_rejections'] is not None else '—'),
            ('平均实际重试次数', round(t['avg_retries'], 2) if t['avg_retries'] is not None else '—'))
    df = pd.DataFrame(data['agents']).set_index('agent').rename(columns={
        'avg_ms': '平均耗时', 'p95_ms': 'P95 耗时', 'executions': '执行', 'skipped': '跳过', 'rejected': '驳回'})
    st.subheader('节点耗时（ms）')
    st.bar_chart(df[['平均耗时', 'P95 耗时']], stack=False, color=['#087F72', '#E59536'])
    st.dataframe(df, use_container_width=True)
    if data['routes']:
        st.subheader('路由与问题复杂度')
        st.dataframe(pd.DataFrame(data['routes']).rename(columns={'route':'路由','complexity':'复杂度','requests':'请求数'}),
                     hide_index=True, use_container_width=True)


def retrieval(data):
    t = data['totals']
    metrics(('最终无依据请求', t['unsupported']), ('其中命中拒答表达', t['refusals']),
            ('无依据拒答率（规则识别）', percent(t['refusals'], t['unsupported'])))
    if not data['retrieval']:
        st.info('暂无业务检索记录')
    for row in sorted(data['retrieval'], key=lambda item: item['supplementary']):
        st.subheader('补充检索' if row['supplementary'] else '首次检索')
        metrics(('检索次数', row['calls']), ('平均总耗时', ms(row['retrieval_total_ms'])),
                ('无证据比例', percent(row['empty'], row['calls'])),
                ('故障码命中率', percent(row['code_hits'], row['code_queries'])))
        metrics(('平均候选数', round(row['candidate_count'], 2)), ('平均返回数', round(row['returned_count'], 2)),
                ('重排耗时占比', percent(row['rerank_ms'], row['retrieval_total_ms'])))
        stages = pd.DataFrame({'阶段': STAGES[:-1], '平均耗时 (ms)': [row[k] for k in TIMINGS[:-1]]})
        st.bar_chart(stages, x='阶段', y='平均耗时 (ms)', horizontal=True, color='#087F72')
        hist = [{'候选数': d['candidates'], '检索次数': d['calls']} for d in data['distribution']
                if d['supplementary'] == row['supplementary']]
        if hist:
            st.bar_chart(pd.DataFrame(hist), x='候选数', y='检索次数', color='#3271A8')


def error_log(hours):
    left, right = st.columns(2)
    module = left.selectbox('模块', ['', *MODULES], format_func=lambda v:v or '全部')
    code = right.selectbox('业务错误码', ['', *sorted(ERRORS)], format_func=lambda v:v or '全部')
    if st.session_state.get('error_filters') != (hours, module, code):
        st.session_state.update(error_filters=(hours, module, code), error_offset=0)
    offset = st.session_state.error_offset
    result = fetch('/monitor/errors', hours=hours, module=module, error_code=code, offset=offset, limit=PAGE_SIZE)
    st.caption('本机最近 4 MiB · ERROR / CRITICAL')
    if result['items']:
        st.dataframe(pd.DataFrame(result['items']), hide_index=True, use_container_width=True)
    else:
        st.info('没有符合条件的错误事件')
    prev, page, nxt = st.columns([1, 4, 1])
    if prev.button('上一页', disabled=not offset):
        st.session_state.error_offset -= PAGE_SIZE
        st.rerun()
    page.caption(f'第 {offset // PAGE_SIZE + 1} 页')
    if nxt.button('下一页', disabled=not result['has_more'] or offset >= 10000):
        st.session_state.error_offset += PAGE_SIZE
        st.rerun()


def timeline(spans):
    rows = []
    for s in spans:
        start = s['attributes'].get('start_ms')
        if start is not None:
            rows.append({'节点': f"{s['sequence']:02} · {s['agent']}", '开始': start,
                         '结束': start+s['duration_ms'], '耗时': s['duration_ms'], '状态': s['status']})
    if rows:
        chart = alt.Chart(pd.DataFrame(rows)).mark_bar(size=13).encode(
            x=alt.X('开始:Q', title='距请求开始（ms）', scale=alt.Scale(zero=True)), x2='结束:Q',
            y=alt.Y('节点:N', sort=None, title=None), color='状态:N',
            tooltip=['节点:N', '状态:N', '开始:Q', '结束:Q', '耗时:Q'])
        st.altair_chart(chart.properties(height=max(110, 27*len(rows))), use_container_width=True)


def traces(hours, errors_only):
    cols = st.columns(4)
    status = cols[0].selectbox('结果', ['failed'] if errors_only else ['', 'success', 'failed', 'disconnected'],
                               format_func=lambda v: v or '全部')
    risk = cols[1].selectbox('风险等级', ['', *RISKS], format_func=lambda v: v or '全部')
    agent = cols[2].selectbox('节点', ['', *AGENTS], format_func=lambda v: v or '全部')
    error = cols[3].selectbox('错误码', ['', *sorted(ERRORS)], format_func=lambda v: v or '全部')
    filters = (hours, status, risk, agent, error, errors_only)
    if st.session_state.get('filters') != filters:
        st.session_state.update(filters=filters, offset=0)
    offset = st.session_state.offset
    result = fetch('/monitor/runs', hours=hours, status=status, risk=risk, agent=agent, error_code=error,
                   offset=offset, limit=PAGE_SIZE)
    items = result['items']
    selected = None
    if items:
        frame = pd.DataFrame(items)[['created_at','request_id','endpoint','status','error_code','duration_ms',
                                     'total_tokens','route','risk_level']]
        frame['created_at'] = pd.to_datetime(frame['created_at'], utc=True, format='mixed').dt.tz_convert('Asia/Shanghai')
        frame = frame.rename(columns={'created_at':'时间','request_id':'请求编号','endpoint':'接口','status':'结果',
                                      'error_code':'错误码','duration_ms':'耗时 (ms)','route':'路由','risk_level':'风险'})
        event = st.dataframe(frame, hide_index=True, use_container_width=True, on_select='rerun',
                             selection_mode='single-row', key=f'list-{filters}-{offset}')
        if event.selection.rows:
            selected = items[event.selection.rows[0]]['request_id']
    else:
        st.info('当前筛选条件下没有记录')
    prev, page, nxt = st.columns([1, 4, 1])
    if prev.button('上一页', disabled=offset == 0):
        st.session_state.offset -= PAGE_SIZE
        st.rerun()
    page.caption(f'第 {offset // PAGE_SIZE + 1} 页')
    if nxt.button('下一页', disabled=not result['has_more']):
        st.session_state.offset += PAGE_SIZE
        st.rerun()
    request_id = st.text_input('精确查询请求编号', placeholder='request_id').strip() or selected
    if not request_id:
        return
    try:
        request_id = str(UUID(request_id))
    except ValueError:
        st.warning('请求编号格式无效')
        return
    detail = fetch('/monitor/runs/' + request_id)
    run = detail['run']
    st.subheader('执行顺序')
    st.caption(f"{request_id} · HTTP {run['http_status']} · {run['error_code'] or run['status']}")
    if detail['spans']:
        timeline(detail['spans'])
        rows = [{'顺序': s['sequence'], '节点': s['agent'], '结果': s['status'], '耗时 (ms)': s['duration_ms'],
                 'Token': s['tokens'], '下一步': s['attributes'].get('next_node'),
                 '补检': s['attributes'].get('supplementary'), '返回条数': s['attributes'].get('returned_count')}
                for s in detail['spans']]
        st.dataframe(rows, hide_index=True, use_container_width=True)
    with st.expander('脱敏记录'):
        st.json(detail)


st.set_page_config(page_title='电池诊断 · 运行监控', layout='wide')
st.sidebar.title('电池诊断监控')
if not st.session_state.get('monitor_key'):
    with st.form('access', clear_on_submit=True):
        st.subheader('管理员登录')
        key = st.text_input('管理员密钥', type='password')
        if st.form_submit_button('登录', type='primary') and key:
            if not key.isascii():
                st.error('管理员密钥格式无效')
                st.stop()
            fetch('/monitor/runs', login_key=key, limit=1)
            st.session_state.monitor_key = key
            st.rerun()
    st.stop()
page = st.sidebar.radio('视图', PAGES)
hours = st.sidebar.selectbox('统计周期', [1, 6, 24, 168, 720], index=2, format_func=lambda v:f'最近 {v} 小时')
st.sidebar.button('刷新', icon=':material/refresh:')
if st.sidebar.button('退出登录', icon=':material/logout:'):
    st.session_state.clear()
    st.rerun()
st.title(page)
if page in PAGES[:3]:
    [overview, agents, retrieval][PAGES.index(page)](fetch('/monitor/summary', hours=hours))
elif page == PAGES[-1] and st.radio('记录类型', ['失败请求', '模块事件'], horizontal=True) == '模块事件':
    error_log(hours)
else:
    traces(hours, page == PAGES[-1])
