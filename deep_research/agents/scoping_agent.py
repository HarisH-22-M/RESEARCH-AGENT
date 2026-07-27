# %%
#agent 1 - question clarification and expanding the user question

import sys
import os

project_root = os.path.abspath("..")
sys.path.append(project_root)

# %%
from typing_extensions import Literal

from langchain_core.messages import HumanMessage, AIMessage, get_buffer_string
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command


# %%
from deep_research.utils import get_today_str
from deep_research.state import AgentState, ClarifyWithUser, ResearchQuestion, AgentInputState
from deep_research.prompt import transform_messages_into_research_topic_prompt, clarify_with_user_instructions


# %%
import os
import getpass

if "GEMINI_API_KEY" not in os.environ:
    os.environ["GEMINI_API_KEY"] = getpass.getpass("Enter your GEMINI_API_KEY: ")



# %%
from langchain_huggingface import ChatHuggingFace , HuggingFaceEndpoint
llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V3.2",
    task="text-generation",
    huggingfacehub_api_token=os.environ.get("HUGGINGFACEHUB_API_TOKEN")
)

model = ChatHuggingFace(llm=llm)

# %%
from langchain_core.output_parsers import PydanticOutputParser

def clarify_with_user(state: AgentState) -> Command[Literal["write_research_brief", "__end__"]]:
    """
    Determine if the user's request contains sufficient information to proceed with research.
    
    Uses structured output to make deterministic decisions and avoid hallucination.
    Routes to either research brief generation or ends with a clarification question.
    """
    parser = PydanticOutputParser(pydantic_object=ClarifyWithUser)
    
    prompt_content = clarify_with_user_instructions.format(
        messages=get_buffer_string(messages=state["messages"]), 
        date=get_today_str()
    )
    prompt_content += "\n\n" + parser.get_format_instructions()

    # Invoke the model
    response_msg = model.invoke([HumanMessage(content=prompt_content)])
    
    try:
        # Parse the plain text JSON into our Pydantic schema
        response = parser.parse(response_msg.content)
    except Exception as e:
        # Fallback if parsing fails
        print(f"Failed to parse structured output for ClarifyWithUser: {e}")
        response = ClarifyWithUser(
            need_clarification=True, 
            question="Could you please clarify your request?", 
            verification=""
        )
    
    # Route based on clarification need
    if response.need_clarification:
        return Command(
            goto=END, 
            update={"messages": [AIMessage(content=response.question)]}
        )
    else:
        return Command(
            goto="write_research_brief", 
            update={"messages": [AIMessage(content=response.verification)]}
        )

# %%
def write_research_brief(state: AgentState):
    """
    Transform the conversation history into a comprehensive research brief.
    
    Uses structured output to ensure the brief follows the required format
    and contains all necessary details for effective research.
    """
    parser = PydanticOutputParser(pydantic_object=ResearchQuestion)
    
    prompt_content = transform_messages_into_research_topic_prompt.format(
        messages=get_buffer_string(state.get("messages", [])),
        date=get_today_str()
    )
    prompt_content += "\n\n" + parser.get_format_instructions()
    
    # Generate research brief from conversation history
    response_msg = model.invoke([HumanMessage(content=prompt_content)])
    
    try:
        response = parser.parse(response_msg.content)
    except Exception as e:
        print(f"Failed to parse structured output for ResearchQuestion: {e}")
        response = ResearchQuestion(research_brief="Research the topic requested by the user.")
    
    # Update state with generated research brief and pass it to the supervisor
    return {
        "research_brief": response.research_brief,
        "supervisor_messages": [HumanMessage(content=f"{response.research_brief}.")]
    }

# %%
graph = StateGraph(AgentState,input_schema=AgentInputState)

graph.add_node("clarify_with_user",clarify_with_user)
graph.add_node("write_research_brief",write_research_brief)

graph.add_edge(START,"clarify_with_user")
graph.add_edge("clarify_with_user","write_research_brief")
graph.add_edge("write_research_brief",END)

app = graph.compile()

# %%
from langchain_core.messages import HumanMessage

result = app.invoke({"messages":(HumanMessage(content="research the best fifa world cup team, more trophies with more win percentage" ))})
print(result['messages'])

# %%
print(result["research_brief"])

