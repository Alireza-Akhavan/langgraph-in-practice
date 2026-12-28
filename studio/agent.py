"""عامل محاسبه‌گر درس ۰۴؛ برای اجرا در Studio با `langgraph dev`."""
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition


def add(a: float, b: float) -> float:
    """a و b را جمع کن."""
    return a + b


def multiply(a: float, b: float) -> float:
    """a را در b ضرب کن."""
    return a * b


def divide(a: float, b: float) -> float:
    """a را بر b تقسیم کن."""
    return a / b


tools = [add, multiply, divide]
llm = ChatOpenAI(model="gpt-5.2")
llm_with_tools = llm.bind_tools(tools, parallel_tool_calls=False)

sys_msg = SystemMessage("تو دستیار محاسبات هستی. برای هر عمل از ابزارها استفاده کن و کوتاه و فارسی جواب بده.")


def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}


builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")

# در Studio و سرور LangGraph checkpointer لازم نیست؛ سرور ماندگاری را خودش فراهم می‌کند.
graph = builder.compile()
