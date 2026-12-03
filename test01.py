from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Literal
from langgraph.graph.message import add_messages, AnyMessage
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage, SystemMessage
from datetime import datetime
import mermaidx

llm = ChatOllama(model="qwen3.5:4b", base_url="http://127.0.0.1:11434")

@tool
def _get_weather(city: str) -> str:
    """查询指定城市天气"""
    return f"{city} 天气晴朗，气温 24℃"

@tool
def _add_num(a: int, b: int) -> int:
    """两个数字相加"""
    return a + b

@tool
def _get_current_time() -> str:
    """获取当前系统时间"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    next: Literal["weather_agent", "math_agent", "time_agent", "answer_node"]

def build_worker(tool_obj, raw_func):
    class SubState(TypedDict):
        messages: Annotated[list[AnyMessage], add_messages]

    def llm_node(state: SubState):
        resp = llm.bind_tools([tool_obj]).invoke(state["messages"])
        return {"messages": [resp]}

    def tool_node(state: SubState):
        last = state["messages"][-1]
        msgs = []
        for tc in last.tool_calls:
            ret = raw_func.func(**tc["args"])
            msgs.append(ToolMessage(content=str(ret), tool_call_id=tc["id"]))
        return {"messages": msgs}

    def route(state: SubState):
        last_msg = state["messages"][-1]
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            return "tool"
        return END

    builder = StateGraph(SubState)
    builder.add_node("llm", llm_node)
    builder.add_node("tool", tool_node)
    builder.add_edge(START, "llm")
    builder.add_conditional_edges("llm", route)
    builder.add_edge("tool", "llm")
    return builder.compile()

weather_agent = build_worker(_get_weather, _get_weather)
math_agent = build_worker(_add_num, _add_num)
time_agent = build_worker(_get_current_time, _get_current_time)

def answer_node(state: State):
    resp = llm.invoke(state["messages"])
    return {"messages": [resp]}

def supervisor_node(state: State):
    prompt = """
你是路由分发器，严格遵守规则：
只输出唯一的一个单词，不能有解释、换行、标点、多余文字。
可选：
weather_agent  天气问题
math_agent      加法计算
time_agent      获取当前时间
answer_node     不需要调用工具，直接由大模型回答
"""
    messages = [SystemMessage(content=prompt)] + state["messages"]
    out = llm.invoke(messages)
    text = out.content.strip()
    allow_list = {"weather_agent", "math_agent", "time_agent", "answer_node"}
    if text not in allow_list:
        text = "answer_node"
    return {"next": text}

main_builder = StateGraph(State)
main_builder.add_node("supervisor", supervisor_node)
main_builder.add_node("weather_agent", weather_agent)
main_builder.add_node("math_agent", math_agent)
main_builder.add_node("time_agent", time_agent)
main_builder.add_node("answer_node", answer_node)

main_builder.add_edge(START, "supervisor")
main_builder.add_conditional_edges(
    "supervisor",
    lambda s: s["next"],
    {
        "weather_agent": "weather_agent",
        "math_agent": "math_agent",
        "time_agent": "time_agent",
        "answer_node": "answer_node"
    }
)
main_builder.add_edge("weather_agent", "supervisor")
main_builder.add_edge("math_agent", "supervisor")
main_builder.add_edge("time_agent", "supervisor")
main_builder.add_edge("answer_node", END)

graph = main_builder.compile()

png_path = r"D:\vs\20261127\20261203\20261203\graph.png"
mmd_code = graph.get_graph().draw_mermaid()
print("==== Mermaid 源码 ====")
print(mmd_code)

try:
    diagram = mermaidx.render(mmd_code)
    diagram.save(png_path, scale=2.0)
    print(f"\n✅ 图片已保存到：{png_path}")
except Exception as e:
    print(f"\n❌ mermaidx 渲染失败：{e}")

if __name__ == "__main__":
    print("\n==== 开始对话 ====")
    current_state: State = {
        "messages": [],
        "next": ""
    }
    while True:
        inp = input("你：")
        if inp == "exit":
            break
        current_state["messages"].append(HumanMessage(content=inp))

        result = graph.invoke(current_state)
        current_state = result

        final_answer = ""
        for m in reversed(result["messages"]):
            if isinstance(m, AIMessage) and m.content.strip():
                final_answer = m.content
                break
        if final_answer:
            print(f"AI：{final_answer}")
