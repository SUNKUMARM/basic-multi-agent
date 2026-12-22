from tools.tavily_tool import tavily_serch
from backend import run_travel_agent

print(tavily_serch("What is the capital of France?"))

result = run_travel_agent("I want to travel to Paris for a week.")
print(result)