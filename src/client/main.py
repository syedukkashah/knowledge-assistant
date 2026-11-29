"""Grounded Part C: one tool-selection round, one execution, one answer round."""
import asyncio
import ollama
from client.agent import Agent, tool_definitions
from client.runtime import connect
from server.config import CONFIG


def mcp_tools_to_ollama_format(mcp_tools):
    return tool_definitions(mcp_tools)


async def run_client():
    async with connect() as (session, tools):
        agent = Agent(session, ollama.AsyncClient(timeout=180), tools, model_name=CONFIG["ollama_model"])
        print("Grounded one-shot RAG. Type quit to leave.")
        while True:
            try:
                question = input("Question: ").strip()
            except EOFError:
                return
            if question.lower() == "quit":
                return
            if not question:
                continue
            result = await agent.run(question, one_shot=True)
            for event in result.trace:
                if event["event"] == "observation":
                    print("Tool:", event["name"], event["arguments"])
                    print(event["text"])
            print(result.answer)
            print("Status:", result.status, result.stop_reason)


def main():
    asyncio.run(run_client())


if __name__ == "__main__":
    main()
