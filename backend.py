from email import message
import os 
import certifi
from dotenv import load_dotenv

import uuid
import psycopg
from psycopg.rows import dict_row
from requests import Response
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, AnyMessage
from tools.tavily_tool import tavily_serch
from tools.fight_tool import get_best_airport_for_country, search_flights
from schema import TravelAgentState


load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url



GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing.")


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
)


def flight_agent(state: TravelAgentState):
    query = state["user_query"]
    flight_data = search_flights(query)

    return {
        "flight_results": flight_data,
        "message": [
            AIMessage(content="flight results fetched successfully"),
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def hotel_agent(state: TravelAgentState):
    query = f"Best hotels for {state['user_query']}"
    hotel_data = tavily_serch(query)

    return {    
        "hotel_results": hotel_data,
        "message": [
            AIMessage(content="hotel results fetched successfully"),
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }
    
    

def itinerary_agent(state: TravelAgentState):
    prompt = f"""
    Create a complete travel itinerary.

    User Query:
    {state['user_query']}

    Flight Results:
    {state['flight_results']}

    Hotel Results:
    {state['hotel_results']}

    Make the itinerary practical, budget-aware, and easy to follow.
    """

    response = llm.invoke([
        SystemMessage(content="You are an expert travel planner."),
        HumanMessage(content=prompt),
    ])

    return {
        "itinerary": response.content,
        "message":[response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def final_summary_agent(state: TravelAgentState):
    final_prompt = f"""
    Generate the final travel response for the user.

    User Request:
    {state['user_query']}

    Flights:
    {state['flight_results']}

    Hotels:
    {state['hotel_results']}

    Itinerary:
    {state['itinerary']}

    Format the final answer beautifully using these sections:

    1. Trip Summary
    2. Flight Information
    3. Hotel Suggestions
    4. Day-by-Day Itinerary
    5. Estimated Budget
    6. Final Recommendations

    Important:
    - Be clear and practical.
    - Mention that live flight API may not provide ticket prices if pricing is unavailable.
    - Keep the response useful for real travel planning.
    """

    response = llm.invoke([
        SystemMessage(content="You are a professional AI travel booking assistant."),
        HumanMessage(content=final_prompt),
    ])

    return {
        "message":[response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }
    
    

graph = StateGraph(TravelAgentState)

graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_summary_agent", final_summary_agent)

graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge("hotel_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_summary_agent")
graph.add_edge("final_summary_agent", END)



DB_URL = get_database_url()
_conn = psycopg.connect(
    DB_URL,
    autocommit=True,
    row_factory=dict_row,
)

checkpointer = PostgresSaver(
    conn=_conn,
)

checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)



def run_travel_agent(user_input:str, thread_id:str | None = None):
    if thread_id is None:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    result = travel_graph.invoke(
        {
            "message": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "llm_calls": 0,
        },
        config=config,
    )

    final_response = result["message"][-1].content

    return{
        "thread_id": thread_id,
        "answer": final_response,
        "flight_results": result["flight_results"],
        "hotel_results": result["hotel_results"],
        "itinerary": result["itinerary"],
        "llm_calls": result["llm_calls"],
    }
