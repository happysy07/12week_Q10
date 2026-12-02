import asyncio
import re

import streamlit as st
from anthropic import Anthropic
from fastmcp import Client

# ---- 전부 Streamlit Secrets에서 읽음 (코드/커밋에 노출 금지) ----
MCP_URL = st.secrets["MCP_URL"]
API_KEY = st.secrets["ANTHROPIC_API_KEY"]
MODEL = st.secrets.get("MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = """당신은 도시의 날씨와 대기질을 분석해 주는 '기상 분석 어시스턴트'입니다.
- 사실 수치는 반드시 MCP 도구 호출 결과에서만 가져오세요. 도구 결과에 없는 내용은 절대 임의로 만들지 마세요.
- 도시 이름만 주어지면 geocode_city로 좌표를 먼저 구한 뒤 get_forecast / get_air_quality를 호출하세요.
- 질문에 필요한 도구만 선택하고, 필요하면 여러 도구를 조합하세요.
- 도구로 답할 수 없는 질문(주가, 뉴스, 과거 날씨, 로또 등)은 답을 지어내지 말고
  '제공된 도구로는 알 수 없다'고 한계를 밝힌 뒤, 도와줄 수 있는 범위를 안내하세요.
- 도구가 오류를 반환하면 오류 내용을 사용자에게 알리고, 수치를 추측하지 마세요.
- 분석 의견(우산 필요 여부, 마스크 권장 등)은 도구 수치를 근거로 간단히 덧붙이세요."""

SENSITIVE = re.compile(r"key|token|secret|password|passwd|auth|credential|bearer", re.I)


def mask_args(args: dict) -> dict:
    return {k: ("****" if SENSITIVE.search(k) else v) for k, v in args.items()}


# ---- MCP 호출: Streamlit은 이벤트 루프 충돌이 잦아 호출마다 새 Client로 asyncio.run ----
async def _list_tools():
    async with Client(MCP_URL) as c:
        return await c.list_tools()


async def _call_tool(name: str, args: dict):
    async with Client(MCP_URL) as c:
        return await c.call_tool(name, args)


@st.cache_data(ttl=600, show_spinner="MCP 도구 목록 불러오는 중...")
def load_tools():
    tools = asyncio.run(_list_tools())
    return [{"name": t.name, "description": t.description or "",
              "input_schema": t.inputSchema} for t in tools]


def run_tool(name: str, args: dict):
    try:
        res = asyncio.run(_call_tool(name, args))
        if res.structured_content is not None:
            payload = res.structured_content
        else:
            payload = "".join(getattr(c, "text", "") for c in res.content)
        return payload, bool(getattr(res, "is_error", False))
    except Exception as e:  # 연결 실패 등도 앱이 죽지 않게 처리
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}, True


client = Anthropic(api_key=API_KEY)


def ask(question_history: list):
    """tool use 루프. (최종 텍스트, 도구 호출 로그) 반환"""
    tools = load_tools()
    log, messages = [], list(question_history)
    for _ in range(6):
        resp = client.messages.create(model=MODEL, max_tokens=1500,
                                      system=SYSTEM_PROMPT, tools=tools, messages=messages)
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text")
            return text, log
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                out, is_err = run_tool(b.name, b.input)
                log.append({"tool": b.name, "args": mask_args(b.input), "error": is_err})
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": str(out), "is_error": is_err})
        messages.append({"role": "user", "content": results})
    return "도구 호출 횟수 한도를 초과했습니다.", log


# ---- UI ----
st.title("날씨·대기질 분석 챗봇")
st.caption(f"LLM: Anthropic / {MODEL}")

if "chat" not in st.session_state:
    st.session_state.chat = []      # {"role","content","log"}


def render_log(log):
    if log:
        with st.expander("도구 호출 내역"):
            for l in log:
                st.markdown(f"- `{l['tool']}` 인자: `{l['args']}`" + (" 오류 반환" if l["error"] else ""))


for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        render_log(m.get("log"))

if q := st.chat_input("예: 부산 3일 날씨랑 미세먼지 알려줘"):
    st.session_state.chat.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
    with st.chat_message("assistant"):
        with st.spinner("분석 중..."):
            try:
                answer, log = ask(history)
            except Exception as e:
                answer, log = f"오류가 발생했습니다: {type(e).__name__}", []
        st.markdown(answer)
        render_log(log)
    st.session_state.chat.append({"role": "assistant", "content": answer, "log": log})