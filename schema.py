import operator
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from pydantic import BaseModel

class TravelAgentState(TypedDict):
    message: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int



class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None