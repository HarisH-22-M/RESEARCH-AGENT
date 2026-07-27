import sys
import os
from dotenv import load_dotenv

load_dotenv()
from pydantic import BaseModel, Field
from typing_extensions import Literal

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, filter_messages

from deep_research.state import ResearcherState, ResearcherOutputState
from deep_research.utils import tavily_search, get_today_str, think_tool
from deep_research.prompt import research_system_prompt, compress_research_system_prompt, compress_research_simple_human_message

from langchain_huggingface import ChatHuggingFace , HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V3.2",
    task="text-generation",
    huggingfacehub_api_token=os.environ.get("HUGGINGFACEHUB_API_TOKEN")
)

model = ChatHuggingFace(llm=llm)
summarization_model = ChatHuggingFace(llm=llm)
compress_model = ChatHuggingFace(llm=llm)

tools = [tavily_search, think_tool]
tools_by_name = {tool.name: tool for tool in tools}

model_with_tools = model.bind_tools(tools)

#what tool to call
def llm_call(state: ResearcherState):
    """Analyze current state and decide on next actions.
    
    The model analyzes the current conversation state and decides whether to:
    1. Call search tools to gather more information
    2. Provide a final answer based on gathered information
    
    Returns updated state with the model's response.
    """
    return {
        "researcher_messages": [
            model_with_tools.invoke(
                [SystemMessage(content=research_system_prompt)] + state["researcher_messages"]
            )
        ]
    }

def tool_node(state: ResearcherState):
    """Execute all tool calls from the previous LLM response.
    
    Executes all tool calls from the previous LLM responses.
    Returns updated state with tool execution results.
    """
    tool_calls = state["researcher_messages"][-1].tool_calls
 
    # Execute all tool calls
    observations = []
    for tool_call in tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observations.append(tool.invoke(tool_call["args"]))
            
    # Create tool message outputs
    tool_outputs = [
        ToolMessage(
            content=observation,
            name=tool_call["name"],
            tool_call_id=tool_call["id"]
        ) for observation, tool_call in zip(observations, tool_calls)
    ]
    
    return {"researcher_messages": tool_outputs}

def compress_research(state: ResearcherState) -> dict:
    """Compress research findings into a concise summary.
    
    Takes all the research messages and tool outputs and creates
    a compressed summary suitable for the supervisor's decision-making.
    """
    
    system_message = compress_research_system_prompt.format(date=get_today_str())
    messages = [SystemMessage(content=system_message)] + state.get("researcher_messages", []) + [HumanMessage(content=compress_research_simple_human_message)]
    response = compress_model.invoke(messages)
    
    # Extract raw notes from tool and AI messages
    raw_notes = [
        str(m.content) for m in filter_messages(
            state["researcher_messages"], 
            include_types=["tool", "ai"]
        )
    ]
    
    return {
        "compressed_research": str(response.content),
        "raw_notes": ["\n".join(raw_notes)]
    }
def should_continue(state: ResearcherState) -> Literal["tool_node", "compress_research"]:
    """Determine whether to continue research or provide final answer.
    
    Determines whether the agent should continue the research loop or provide
    a final answer based on whether the LLM made tool calls.
    
    Returns:
        "tool_node": Continue to tool execution
        "compress_research": Stop and compress research
    """
    messages = state["researcher_messages"]
    last_message = messages[-1]
    
    # If the LLM makes a tool call, continue to tool execution
    if last_message.tool_calls:
        return "tool_node"
    # Otherwise, we have a final answer
    return "compress_research"

graph = StateGraph(ResearcherState,output_schema=ResearcherOutputState)

graph.add_node("llm_call",llm_call)
graph.add_node("tool_node",tool_node)
graph.add_node("compress_research",compress_research)

graph.add_edge(START,"llm_call")
graph.add_conditional_edges(
    "llm_call",
    should_continue,
    {
        "tool_node":"tool_node",
        "compress_research":"compress_research"
    },
)
graph.add_edge("tool_node","llm_call")
graph.add_edge("compress_research",END)

research_agent = graph.compile()

from langchain_core.messages import HumanMessage
research_brief = '''I need to research and identify the best FIFA World Cup team, based on two primary criteria: the total number of FIFA World Cup trophies won and their overall win percentage across all FIFA World Cup matches played. I should analyze historical data for all participating teams, comparing them based on these two metrics to determine which team demonstrates the highest achievement.'''
result = research_agent.invoke({"researcher_messages": [HumanMessage(content=f"{research_brief}.")]})
print(result['researcher_messages'])