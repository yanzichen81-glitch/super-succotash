import os
import operator
from typing import Annotated, List, Union, TypedDict
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, END

# 加载环境变量
load_dotenv()

# 1. 定义状态 (State)
class AgentState(TypedDict):
    task: str
    plan: List[str]
    content_drafts: Annotated[list, operator.add]
    audit_results: List[dict]
    iteration: int
    final_output: str

# 初始化模型 (默认使用 deepseek-chat)
llm = ChatOpenAI(model="deepseek-chat", temperature=0.7)

# --- Agent 节点定义 ---

def planner_agent(state: AgentState):
    """策划 Agent：负责任务拆解"""
    print("\n[Planner] -> 正在制定策划方案...")
    prompt = f"任务内容：{state['task']}\n请将其分解为适合 小红书、知乎、Twitter 的具体营销执行步骤。"
    response = llm.invoke(prompt)
    return {"plan": [response.content]}

def creator_agent(state: AgentState):
    """创作 Agent：负责多平台文案生成"""
    print("[Creator] -> 正在生成文案内容...")
    context = "\n".join(state['plan'])
    prompt = f"根据以下计划生成对应平台的文案（小红书需带标签、知乎需专业深度、Twitter需精炼）：\n{context}"
    response = llm.invoke(prompt)
    return {"content_drafts": [response.content]}

def auditor_agent(state: AgentState):
    """审核 Agent：负责合规性检查与反思"""
    print("[Auditor] -> 正在进行合规性与质量审核...")
    drafts = state['content_drafts'][-1]
    prompt = f"请作为高级合规官审核以下文案。如果完全合格，请回复'审核通过'。如果不合格，请指出具体问题并给出详细修改意见：\n{drafts}"
    response = llm.invoke(prompt)
    
    passed = "审核通过" in response.content and "不通过" not in response.content
    if passed:
        print("  => 审核结论：✅ 通过")
    else:
        print("  => 审核结论：❌ 不通过，要求修正。")
    
    return {
        "audit_results": [{"passed": passed, "feedback": response.content}],
        "iteration": state['iteration'] + 1
    }

def publisher_agent(state: AgentState):
    """发布 Agent：最后汇总输出"""
    print("[Publisher] -> 内容审核完毕，准备输出最终版本...")
    return {"final_output": f"=== 最终发布版 ===\n{state['content_drafts'][-1]}"}

# --- 构建逻辑图 ---

def routing_logic(state: AgentState):
    """路由逻辑：决定是继续修改还是结束"""
    last_audit = state["audit_results"][-1]
    if last_audit["passed"] or state["iteration"] >= 3:
        return "finish"
    return "revise"

workflow = StateGraph(AgentState)

workflow.add_node("planner", planner_agent)
workflow.add_node("creator", creator_agent)
workflow.add_node("auditor", auditor_agent)
workflow.add_node("publisher", publisher_agent)

workflow.set_entry_point("planner")
workflow.add_edge("planner", "creator")
workflow.add_edge("creator", "auditor")

workflow.add_conditional_edges(
    "auditor",
    routing_logic,
    {
        "revise": "creator",
        "finish": "publisher"
    }
)
workflow.add_edge("publisher", END)

# 编译应用
app = workflow.compile()

if __name__ == "__main__":
    task = "推广一款主打隐私安全的国产大模型桌面客户端，强调本地运行和不留痕迹。"
    print(f"--- 任务启动：{task} ---")
    
    inputs = {
        "task": task,
        "plan": [],
        "content_drafts": [],
        "audit_results": [],
        "iteration": 0,
        "final_output": ""
    }
    
    result = app.invoke(inputs, {"recursion_limit": 50})
    print("\n" + "="*50)
    print(result["final_output"])
