from tavily import TavilyClient
import os
from dotenv import load_dotenv

load_dotenv()

client = TavilyClient(
    api_key= os.getenv("TAVILY_API_KEY")
)

def tavily_serch(query:str) -> str:
    response = client.search(
        query= query,
        max_results= 5
    )

    result =[]

    for key, value in enumerate(response["results"],1):
        title = value.get("title", "Unknown Title")
        url = value.get("url", "")
        snippet = value.get("content", "").strip()

        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "..."

        result.append(f"#{key} **{title}**\n{url}\n{snippet}\n")

    return "\n\n".join(result)


if __name__ == "__main__":
    print(tavily_serch("What is the capital of France?"))